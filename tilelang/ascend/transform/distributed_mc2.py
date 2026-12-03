"""Verify the first standalone MC2 protocol without introducing Jetty IR."""

from tvm import tirx

from .distributed_p0 import _op_name, _PREFIX

_MC2_OPS = {"mc2_all_gather", "mc2_commit", "mc2_wait"}


def verify_mc2_protocol(body):
    def name(call):
        return _op_name(call).removeprefix(_PREFIX)

    def calls(node):
        result = []
        tirx.stmt_functor.post_order_visit(node, lambda n: result.append(n) if name(n) in _MC2_OPS else None)
        return result

    protocol = calls(body)
    if [name(op) for op in protocol] != ["mc2_all_gather", "mc2_commit", "mc2_wait"]:
        raise ValueError("MC2 pilot requires exactly one Prepare -> Commit -> Wait")
    allowed = False

    def verify(node):
        nonlocal allowed
        if isinstance(node, tirx.SeqStmt):
            found = [
                stmt for stmt in node.seq
                if isinstance(stmt, (tirx.Bind, tirx.Evaluate)) and name(stmt.value) in _MC2_OPS
            ]
            if len(found) == 3 and isinstance(found[0], tirx.Bind) and all(isinstance(s, tirx.Evaluate) for s in found[1:]):
                allowed = all(stmt.value.args[0].same_as(found[0].var) for stmt in found[1:])
        if isinstance(node, (tirx.IfThenElse, tirx.For, tirx.While)) and calls(node):
            raise ValueError("MC2 pilot does not support conditionally or repeatedly executing the protocol")

    tirx.stmt_functor.post_order_visit(body, verify)
    if not allowed:
        raise ValueError("MC2 Prepare -> Commit -> Wait must use the same Work in one block")
