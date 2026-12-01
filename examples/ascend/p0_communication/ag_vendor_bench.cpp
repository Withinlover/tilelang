// Isolated CANN 9.1 benchmark: production ACLNN AG+GEMM vs HCCL+ACLNN MM.
#include <acl/acl.h>
#include <aclnn/acl_meta.h>
#include <aclnnop/aclnn_all_gather_matmul.h>
#include <aclnnop/aclnn_all_gather_matmul_v2.h>
#include <aclnnop/aclnn_mm.h>
#include <hccl/hccl.h>
#include <hccl/hccl_comm.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <pthread.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {
constexpr int M = 2048, K = 256, world = 2, rounds = 24, warmup = 4, batch = 8;
int N = 256;
using fp16 = aclFloat16;
static_assert(sizeof(fp16) == 2);
const char *labels[] = {"serial", "fused"};
struct Shared { pthread_barrier_t barrier; HcclRootInfo root; int32_t ids[world]; double times[world][2][rounds]; };
Shared *shared;
bool launch_fused = true, launch_serial = true, use_v2 = false;
std::string gather_form = "empty";

void check(int rc, const char *what) {
  if (rc) {
    const char *err = aclGetRecentErrMsg();
    throw std::runtime_error(std::string(what) + ": " + std::to_string(rc) +
                             (err && *err ? std::string(": ") + err : ""));
  }
}
#define CHECK(e) check(static_cast<int>(e), #e)
void require(bool ok, const char *what) {
  if (!ok) throw std::runtime_error(what);
}
void barrier() {
  const int rc = pthread_barrier_wait(&shared->barrier);
  if (rc != PTHREAD_BARRIER_SERIAL_THREAD) CHECK(rc);
}
struct Dev {
  void *ptr{};
  explicit Dev(size_t bytes) { if (bytes) CHECK(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_NORMAL_ONLY)); }
  ~Dev() { if (ptr) (void)aclrtFree(ptr); }
  Dev(const Dev &) = delete;
  Dev &operator=(const Dev &) = delete;
};
struct Tensor {
  aclTensor *p{};
  Tensor(void *addr, int64_t rows, int64_t cols, bool trans = false) {
    int64_t dims[]{rows, cols}, storage[]{trans ? cols : rows, trans ? rows : cols};
    int64_t stride[]{trans ? 1 : std::max<int64_t>(cols, 1), trans ? rows : 1};
    p = aclCreateTensor(dims, 2, ACL_FLOAT16, stride, 0, ACL_FORMAT_ND, storage, 2, addr);
    require(p, "aclCreateTensor failed");
  }
  ~Tensor() { if (p) (void)aclDestroyTensor(p); }
  Tensor(const Tensor &) = delete;
};
void h2d(void *dst, const void *src, size_t bytes) {
  CHECK(aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
}
void d2h(void *dst, const void *src, size_t bytes) {
  CHECK(aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
}
float a(int rank, int m, int k) { return ((13*rank + 7*m + 11*k + m/32)%31-15)/16.0f; }
float b(int rank, int n, int k, bool dense) {
  return dense ? ((17*rank + 3*n + 5*k + n/8)%29-14)/16.0f : float(k == (n + rank*17)%K);
}
void bench(int rank, HcclComm comm, aclrtStream stream) {
  std::array<char, 128> comm_name{};
  CHECK(HcclGetCommName(comm, comm_name.data()));
  {
    const size_t input_count = M*K, gathered_count = world*input_count, weight_count = N*K;
    const size_t out_count = world*M*N;
    Dev x(input_count*sizeof(fp16)), w(weight_count*sizeof(fp16)), y(out_count*sizeof(fp16)),
        gathered(gathered_count*sizeof(fp16)), empty_buffer(32);
    Tensor xt(x.ptr, M, K), wt(w.ptr, K, N, true), yt(y.ptr, world*M, N),
           gt(gathered.ptr, world*M, K), et(empty_buffer.ptr, 0, K);
    uint64_t serial_bytes{}, fused_bytes{};
    aclOpExecutor *serial_executor{}, *fused_executor{};
    if (launch_serial) {
      CHECK(aclnnMmGetWorkspaceSize(gt.p, wt.p, yt.p, 0, &serial_bytes, &serial_executor));
      CHECK(aclSetAclOpExecutorRepeatable(serial_executor));
    }
    if (launch_fused) {
      auto *target = gather_form == "empty" ? et.p : (gather_form == "full" ? gt.p : nullptr);
      if (use_v2) {
        CHECK(aclnnAllGatherMatmulV2GetWorkspaceSize(xt.p, wt.p, nullptr, nullptr, nullptr, nullptr, 0,
                                                   comm_name.data(), 0, 0, 1, 0, "ccu",
                                                   yt.p, target, nullptr,
                                                   &fused_bytes, &fused_executor));
      } else {
        CHECK(aclnnAllGatherMatmulGetWorkspaceSize(xt.p, wt.p, nullptr, comm_name.data(), 0, 0, 1,
                                                 yt.p, target, &fused_bytes, &fused_executor));
      }
      CHECK(aclSetAclOpExecutorRepeatable(fused_executor));
    }
    Dev serial_work(serial_bytes), fused_work(fused_bytes);
    std::printf("rank=%d workspace_serial=%lu workspace_fused=%lu gather=%s\n", rank,
                serial_bytes, fused_bytes, gather_form.c_str());
    barrier();
    const auto enqueue = [&](int variant) {
      if (!variant) {
        CHECK(HcclAllGather(x.ptr, gathered.ptr, input_count, HCCL_DATA_TYPE_FP16, comm, stream));
        CHECK(aclnnMm(serial_work.ptr, serial_bytes, serial_executor, stream));
      } else if (use_v2) {
        CHECK(aclnnAllGatherMatmulV2(fused_work.ptr, fused_bytes, fused_executor, stream));
      } else {
        CHECK(aclnnAllGatherMatmul(fused_work.ptr, fused_bytes, fused_executor, stream));
      }
    };
    const auto synchronize = [&] { CHECK(aclrtSynchronizeStreamWithTimeout(stream, 10000)); };
    std::vector<fp16> xh(input_count), wh(weight_count), lhs(gathered_count);
    std::vector<fp16> yh(out_count), ref(out_count);
    std::vector<float> lhs_f(gathered_count), w_f(weight_count);
    for (const bool dense : {false, true}) {
      for (int p=0; p<world; ++p)
        for (int m=0; m<M; ++m)
          for (int k=0; k<K; ++k) lhs[(p*M+m)*K+k] = aclFloatToFloat16(lhs_f[(p*M+m)*K+k] = a(p,m,k));
      std::copy_n(lhs.begin()+rank*M*K, input_count, xh.begin());
      for (int n=0; n<N; ++n)
        for (int k=0; k<K; ++k) wh[n*K+k] = aclFloatToFloat16(w_f[n*K+k] = b(rank,n,k,dense));
      for (int m=0; m<world*M; ++m)
        for (int n=0; n<N; ++n) {
          float sum{};
          if (!dense) sum = lhs_f[m*K+(n+rank*17)%K];
          else for (int k=0; k<K; ++k) sum += lhs_f[m*K+k]*w_f[n*K+k];
          ref[m*N+n] = aclFloatToFloat16(sum);
        }
      h2d(x.ptr,xh.data(),xh.size()*sizeof(fp16)); h2d(w.ptr,wh.data(),wh.size()*sizeof(fp16));
      barrier();
      for (int v=0; v<2; ++v) {
        if ((v==0 && !launch_serial)||(v==1 && !launch_fused)) continue;
        CHECK(aclrtMemset(y.ptr,yh.size()*sizeof(fp16),0xff,yh.size()*sizeof(fp16)));
        if (v==1 && gather_form=="full")
          CHECK(aclrtMemset(gathered.ptr,gathered_count*sizeof(fp16),0xff,gathered_count*sizeof(fp16)));
        barrier();
        enqueue(v); synchronize(); d2h(yh.data(),y.ptr,yh.size()*sizeof(fp16));
        float max_abs{};
        for (size_t i=0; i<yh.size(); ++i) {
          if (yh[i] != ref[i] && aclFloat16ToFloat(yh[i]) != aclFloat16ToFloat(ref[i])) {
            std::fprintf(stderr,"rank=%d v=%s dense=%d at (%zu,%zu) actual=%g ref=%g\n",
                         rank,labels[v],dense,i/N,i%N,aclFloat16ToFloat(yh[i]),aclFloat16ToFloat(ref[i]));
            throw std::runtime_error("FP16 result differs");
          }
          max_abs = std::max(max_abs,std::abs(aclFloat16ToFloat(yh[i])-aclFloat16ToFloat(ref[i])));
        }
        if (v==0 || gather_form == "full") {
          std::vector<fp16> gh(gathered_count);
          d2h(gh.data(),gathered.ptr,gathered_count*sizeof(fp16));
          require(gh==lhs,"AllGather output differs from expected rank-ordered activation");
        }
        std::printf("rank=%d v=%s reference=%s elements=%zu exact PASS max_abs=%g\n",
                    rank,labels[v],dense?"dense":"fingerprint",yh.size(),max_abs);
      }
      barrier();
    }
    aclrtEvent start{}, end{};
    CHECK(aclrtCreateEventExWithFlag(&start, ACL_EVENT_TIME_LINE));
    CHECK(aclrtCreateEventExWithFlag(&end, ACL_EVENT_TIME_LINE));
    for (int i = -warmup; i<rounds; ++i)
      for (int j=0; j<2; ++j) {
        const int v = j ^ ((i + warmup) & 1);
        if ((v==0 && !launch_serial)||(v==1 && !launch_fused)) continue;
        barrier(); CHECK(aclrtRecordEvent(start, stream));
        for (int t=0; t<batch; ++t) enqueue(v);
        CHECK(aclrtRecordEvent(end, stream)); synchronize();
        float ms{}; CHECK(aclrtEventElapsedTime(&ms,start,end));
        require(std::isfinite(ms) && ms>0, "invalid ACL event timing");
        if (i>=0) shared->times[rank][v][i] = ms*1000/batch;
      }
    CHECK(aclrtDestroyEvent(end)); CHECK(aclrtDestroyEvent(start));
    if (fused_executor) CHECK(aclDestroyAclOpExecutor(fused_executor));
    if (serial_executor) CHECK(aclDestroyAclOpExecutor(serial_executor));
  }
  barrier();
}
void run(int rank, int id) {
  CHECK(aclInit(nullptr));
  CHECK(aclrtSetDevice(id));
  CHECK(aclrtGetPhyDevIdByUserDevId(id, &shared->ids[rank]));
  std::printf("rank=%d logical=%d physical=%d soc=%s\n", rank, id, shared->ids[rank], aclrtGetSocName());
  barrier();
  require(shared->ids[0] != shared->ids[1], "expected distinct devices");
  if (!rank) CHECK(HcclGetRootInfo(&shared->root));
  barrier();
  HcclComm comm{};
  CHECK(HcclCommInitRootInfo(world, &shared->root, rank, &comm));
  aclrtStream stream{};
  CHECK(aclrtCreateStream(&stream));
  bench(rank,comm,stream);
  CHECK(aclrtDestroyStream(stream));
  CHECK(HcclCommDestroy(comm)); CHECK(aclFinalize());
}

void run_threads(int *ids) {
  CHECK(aclInit(nullptr));
  std::array<aclrtContext,world> contexts{};
  std::array<aclrtStream,world> streams{};
  std::array<HcclComm,world> comms{};
  for (int rank=0;rank<world;++rank) {
    CHECK(aclrtSetDevice(ids[rank]));
    CHECK(aclrtGetPhyDevIdByUserDevId(ids[rank],&shared->ids[rank]));
    std::printf("rank=%d logical=%d physical=%d soc=%s\n", rank, ids[rank], shared->ids[rank], aclrtGetSocName());
    CHECK(aclrtCreateContext(&contexts[rank],ids[rank]));
    CHECK(aclrtCreateStream(&streams[rank]));
  }
  require(shared->ids[0]!=shared->ids[1],"expected distinct devices");
  CHECK(HcclCommInitAll(world,ids,comms.data()));
  std::array<std::thread,world> workers;
  for(int rank=0;rank<world;++rank) {
    workers[rank]=std::thread([&,rank] {
      try {
        CHECK(aclrtSetCurrentContext(contexts[rank]));
        bench(rank,comms[rank],streams[rank]);
        CHECK(HcclCommDestroy(comms[rank]));
        CHECK(aclrtDestroyStream(streams[rank]));
        CHECK(aclrtDestroyContext(contexts[rank]));
      } catch(const std::exception &e) {
        std::fprintf(stderr,"rank=%d %s\n",rank,e.what());
        std::_Exit(1);
      }
    });
  }
  for(auto &worker:workers) worker.join();
  CHECK(aclFinalize());
}
}
int main(int argc, char **argv) {
  std::setvbuf(stdout,nullptr,_IOLBF,0);
  try {
    require(argc==5||argc==6,"usage: ag_vendor <logical0> <logical1> <N> <empty|full|null> [both|serial|fused]");
    int ids[]{std::stoi(argv[1]),std::stoi(argv[2])};
    N = std::stoi(argv[3]); gather_form = argv[4];
    use_v2 = std::getenv("AG_VENDOR_CCU") != nullptr;
    std::printf("official_route=%s\n", use_v2 ? "aclnnAllGatherMatmulV2/ccu" : "aclnnAllGatherMatmul/v1");
    require(N==256||N==128,"unsupported N");
    require(gather_form=="empty"||gather_form=="full"||gather_form=="null","invalid gather choice");
    if (argc==6) {
      const std::string v=argv[5];
      require(v=="both"||v=="fused"||v=="serial","invalid version");
      launch_serial=v!="fused"; launch_fused=v!="serial";
    }
    void *p=mmap(nullptr,sizeof(Shared),PROT_READ|PROT_WRITE,MAP_SHARED|MAP_ANONYMOUS,-1,0);
    require(p!=MAP_FAILED,"mmap failed");
    shared = new(p) Shared{};
    pthread_barrierattr_t attr{};
    CHECK(pthread_barrierattr_init(&attr));
    CHECK(pthread_barrierattr_setpshared(&attr,PTHREAD_PROCESS_SHARED));
    CHECK(pthread_barrier_init(&shared->barrier,&attr,world));
    CHECK(pthread_barrierattr_destroy(&attr));
    std::printf("shape M/rank=%d K=%d N=%d world=%d dtype=f16 rounds=%d batch=%d\n",M,K,N,world,rounds,batch);
    if (std::getenv("AG_VENDOR_INIT_ALL")) run_threads(ids);
    else {
    pid_t children[world]{};
    for (int i=0; i<world; ++i) {
      children[i]=fork();
      if (children[i]==0) {
        try { run(i,ids[i]); std::_Exit(0); }
        catch (const std::exception &e) { std::fprintf(stderr,"rank=%d %s\n",i,e.what()); std::_Exit(1); }
      }
      if (children[i]<0) {
        if (i>0) { kill(children[0],SIGTERM); waitpid(children[0],nullptr,0); }
        throw std::runtime_error("fork failed");
      }
    }
    for (int left=world; left; --left) {
      int status{}; pid_t pid{};
      do { pid=waitpid(-1,&status,0); } while (pid<0&&errno==EINTR);
      require(pid>0,"waitpid failed");
      if (!WIFEXITED(status)||WEXITSTATUS(status)!=0) {
        if (left==world) {
          const pid_t other=children[0]==pid?children[1]:children[0];
          kill(other,SIGTERM); while (waitpid(other,nullptr,0)<0&&errno==EINTR) {}
        }
        return 1;
      }
    }
    }
    std::vector<double> ms[2];
    for (int i=0; i<rounds; ++i) {
      std::printf("paired round=%d",i);
      for (int v=0; v<2; ++v) {
        if ((v==0 && !launch_serial)||(v==1 && !launch_fused)) continue;
        const double x=std::max(shared->times[0][v][i],shared->times[1][v][i]);
        ms[v].push_back(x); std::printf(" %s_us=%.3f",labels[v],x);
      }
      std::printf("\n");
    }
    for(int i=0;i<2;++i) if(!ms[i].empty()) {
      auto &a=ms[i]; std::sort(a.begin(),a.end());
      std::printf("%s max-rank p50=%.3f us range=[%.3f,%.3f]\n",labels[i],(a[rounds/2-1]+a[rounds/2])/2,a.front(),a.back());
    }
    CHECK(pthread_barrier_destroy(&shared->barrier)); CHECK(munmap(shared,sizeof(Shared)));
  } catch (const std::exception &e) {
    std::fprintf(stderr,"%s\n",e.what()); return 1;
  }
}
