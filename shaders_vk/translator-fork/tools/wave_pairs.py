"""translator-fork --lane-pairs: the emulated wave64 with two console lanes in each invocation.

Thread t of the Metal group (SIMD group t / 32, lane t % 32) holds console lanes L0 = 64 (t / 32) + t % 32 and
L1 = L0 + 32: one wave is one SIMD group. Every per-invocation variable of the round-loop translation exists twice
(slot 0 keeps its ids, slot 1 gets "_p1" copies); both slots of a thread are lanes of one wave, so they are always
in the same segment: one switch over slot 0's %pc runs each case for slot 0, then for slot 1. The exchange
protocol through %x_buf is unchanged (each slot writes its lane's slot, mask words are ORed), but a round is now
wave-local: each SIMD group runs its slots' segments, then a subgroup barrier orders %x_buf (and memory) for the
wave, until both slots of every thread are done or wait at s_barrier (a subgroup vote, so the trip count is uniform
in the SIMD group). Only then does the group meet at the workgroup barrier, with the old counts (lanes not done,
lanes neither done nor waiting) deciding the end and the s_barrier release. Threads past L / 2 hold no lanes: they
start done and only take part in the workgroup barriers, so the program is exact with L / 2 threads a group or
more (the console's L included). Every slot runs at most CAP rounds in all (then it is forced done), on top of the
module's loop guards.
"""
import re

ON = False
CAP = 1 << 15
SUFFIX = "_p1"

_DEF = re.compile(r"^\s*(%[\w.]+) = (Op\w+)")
_ID = re.compile(r"%[\w.]+")


def add_arguments(ap):
    ap.add_argument("--lane-pairs", action="store_true",
                    help="translator-fork (tools/wave_pairs.py): under --wave64-emulate, mesh shaders hold two console "
                         "lanes an invocation, one SIMD group a wave; exchange rounds are wave-local (subgroup barrier), "
                         "the workgroup barrier only at s_barrier; round-loop form (no structured plan)")


def configure(a):
    global ON
    ON = bool(getattr(a, "lane_pairs", False))


def active(g):
    return ON and g.emulate and g.stage == "ms"


def wants_plan(g):
    return not active(g)


def caps(g):
    if active(g):
        g.uses_vote = True


def _strip(lines):
    return [l.strip() for l in lines if l.strip()]


def _defs(lines):
    out = set()
    for l in lines:
        m = _DEF.match(l)
        if m:
            out.add(m.group(1))
    return out


def _rename(lines, names, extra):
    def sub(m):
        t = m.group(0)
        if t in extra:
            return extra[t]
        return t + SUFFIX if t in names else t
    return [_ID.sub(sub, l) for l in lines]


def _lane_loads(lines, li):
    out = []
    for l in lines:
        m = re.match(r"^(%[\w.]+) = OpLoad %uint %local_index$", l)
        if m:
            out.append(f"{m.group(1)} = OpCopyObject %uint {li}")
            continue
        if "%local_index" in l or "%local_id" in l:
            raise ValueError("lane pairs: unexpected use of the invocation index: " + l)
        out.append(l)
    return out


def transform(g, out, body, tail):
    """(out, body, tail) of assemble for an emulated mesh shader in round-loop form -> the same with lane pairs."""
    c = g.cu
    size = g.ms["size"]
    threads = size[0] * size[1] * size[2]
    lanes = g.x_lanes
    if threads != lanes or lanes % 64:
        raise ValueError("lane pairs: %d threads for %d lanes (whole waves only)" % (threads, lanes))
    waves, x_mask, x_sched, x_sink = g.x_sizes()
    at = next(i for i, l in enumerate(out) if l.startswith("%main = OpFunction"))
    head, fn = out[:at], out[at:]
    if fn[1] != "%entry = OpLabel":
        raise ValueError("lane pairs: main has no entry label")
    fn_vars = [l for l in fn[2:] if " = OpVariable " in l]
    fn_pro = [l for l in fn[2:] if " = OpVariable " not in l]
    b = _strip(body)
    i_lh = b.index("OpBranch %loop_head")
    i_sw = next(i for i, l in enumerate(b) if l.startswith("OpSwitch %pcv %sw_default "))
    i_def = b.index("%sw_default = OpLabel")
    i_exit = b.index("%loop_exit = OpLabel")
    switch = b[i_sw]
    blocks = b[i_sw + 1:i_def]
    # %x_bar has exactly one producer, s_barrier (rdna2spirv.py:8840). A segment that never sets it means no
    # lane can be waiting at a workgroup barrier, so the round-end rendezvous is dead weight (see below).
    has_bar = any("OpStore %x_bar %true" in l for l in blocks)
    for l in blocks:
        if l.startswith(("OpControlBarrier", "OpReturn", "OpKill", "OpTerminateInvocation", "OpEmitMeshTasksEXT")):
            raise ValueError("lane pairs: a segment holds " + l.split()[0])
        if "%x_itv" in l or "%x_s " in l or l.endswith("%x_s"):
            raise ValueError("lane pairs: a segment reads the round head")
    t = _strip(tail.split("\n"))
    i_set = next(i for i, l in enumerate(t) if l.startswith("OpSetMeshOutputsEXT"))
    i_ret = t.index("OpReturn")
    epi_shared, epi_slot, epi_end = t[:i_set + 1], t[i_set + 1:i_ret], t[i_ret:]
    if not epi_shared[0].startswith("OpControlBarrier"):
        raise ValueError("lane pairs: unexpected mesh epilogue")

    slot_pro = ["%x_li = OpCopyObject %uint %pl_li0", f"%x_lane = OpBitwiseAnd %uint %x_li {c(63)}",
                f"%x_wave = OpShiftRightLogical %uint %x_li {c(6)}",
                f"%x_wbase = OpBitwiseAnd %uint %x_li {c(0xFFFFFFC0)}"]
    slot_code = fn_pro + slot_pro + blocks + epi_slot
    names = _defs(fn_vars + slot_code)
    names.discard("%entry")
    one = {"%pl_li0": "%pl_li1"}

    def slot(lines, s):
        lines = _lane_loads(lines, "%%pl_li%d" % s)
        return _rename(lines, names, one) if s else lines

    cases = switch[len("OpSwitch %pcv %sw_default "):]
    L = []
    L += fn_vars + _rename(fn_vars, names, one)
    L += ["%pl_tot = OpVariable %_ptr_Function_uint Function %c0",
          "%pl_ot = OpVariable %_ptr_Function_uint Function %c0"]
    L += ["%pl_t = OpLoad %uint %local_index",
          f"%pl_w = OpShiftRightLogical %uint %pl_t {c(5)}", f"%pl_l = OpBitwiseAnd %uint %pl_t {c(31)}",
          f"%pl_wb = OpShiftLeftLogical %uint %pl_w {c(6)}", "%pl_li0 = OpIAdd %uint %pl_wb %pl_l",
          f"%pl_li1 = OpIAdd %uint %pl_li0 {c(32)}", f"%pl_on = OpULessThan %bool %pl_t {c(lanes // 2)}",
          "%pl_off = OpLogicalNot %bool %pl_on"]
    L += slot(fn_pro, 0) + slot(fn_pro, 1)
    L += slot(slot_pro, 0) + slot(slot_pro, 1)
    zero = x_sink - x_mask
    for k in range(-(-zero // (lanes // 2))):
        L += [f"%pl_z{k} = OpIAdd %uint %pl_t {c(k * (lanes // 2))}",
              f"%pl_zm{k} = OpExtInst %uint %glsl UMin %pl_z{k} {c(zero - 1)}",
              f"%pl_zi{k} = OpIAdd %uint %pl_zm{k} {c(x_mask)}",
              f"%pl_zp{k} = OpAccessChain %_ptr_WG_uint_x %x_buf %pl_zi{k}",
              f"OpAtomicStore %pl_zp{k} {c(2)} {c(0)} {c(0)}"]
    L += ["OpStore %done %pl_off", "OpStore %done" + SUFFIX + " %pl_off",
          f"OpControlBarrier {c(2)} {c(2)} {c(0x948)}",
          "OpBranch %pl_oh", "%pl_oh = OpLabel", "OpLoopMerge %pl_ox %pl_oc None", "OpBranch %pl_ob",
          "%pl_ob = OpLabel", "%pl_otv = OpLoad %uint %pl_ot",
          f"%pl_on1 = OpIAdd %uint %pl_otv {c(1)}", f"%pl_osn = OpUMod %uint %pl_on1 {c(3)}",
          f"%pl_oq0 = OpIMul %uint %pl_osn {c(2)}", f"%pl_oq1 = OpIAdd %uint %pl_oq0 {c(x_sched)}",
          f"%pl_oq2 = OpIAdd %uint %pl_oq1 {c(1)}", f"%pl_oql = OpIEqual %bool %pl_t {c(0)}",
          f"%pl_oq3 = OpSelect %uint %pl_oql %pl_oq1 {c(x_sink)}", f"%pl_oq4 = OpSelect %uint %pl_oql %pl_oq2 {c(x_sink)}",
          "%pl_oqp3 = OpAccessChain %_ptr_WG_uint_x %x_buf %pl_oq3", f"OpAtomicStore %pl_oqp3 {c(2)} {c(0)} {c(0)}",
          "%pl_oqp4 = OpAccessChain %_ptr_WG_uint_x %x_buf %pl_oq4", f"OpAtomicStore %pl_oqp4 {c(2)} {c(0)} {c(0)}",
          "OpBranch %pl_ih", "%pl_ih = OpLabel", "OpLoopMerge %pl_ix %pl_ic None", "OpBranch %pl_ib",
          "%pl_ib = OpLabel", "%pl_itv = OpLoad %uint %x_it",
          f"%pl_n1 = OpIAdd %uint %pl_itv {c(1)}", f"%pl_sn = OpUMod %uint %pl_n1 {c(3)}",
          f"%pl_m0 = OpIMul %uint %pl_sn {c(waves)}", "%pl_m1 = OpIAdd %uint %pl_m0 %x_wave",
          f"%pl_m2 = OpIMul %uint %pl_m1 {c(2)}", f"%pl_m3 = OpIAdd %uint %pl_m2 {c(x_mask)}",
          f"%pl_m4 = OpIAdd %uint %pl_m3 {c(1)}", f"%pl_ml0 = OpIEqual %bool %x_lane {c(0)}",
          "%pl_ml = OpLogicalAnd %bool %pl_ml0 %pl_on",
          f"%pl_m5 = OpSelect %uint %pl_ml %pl_m3 {c(x_sink)}", f"%pl_m6 = OpSelect %uint %pl_ml %pl_m4 {c(x_sink)}",
          "%pl_mp5 = OpAccessChain %_ptr_WG_uint_x %x_buf %pl_m5", f"OpAtomicStore %pl_mp5 {c(2)} {c(0)} {c(0)}",
          "%pl_mp6 = OpAccessChain %_ptr_WG_uint_x %x_buf %pl_m6", f"OpAtomicStore %pl_mp6 {c(2)} {c(0)} {c(0)}"]
    case_ids = set(_ID.findall(cases))
    chunks, cur = [], None
    for l in blocks:
        m = re.match(r"^(%[\w.]+) = OpLabel$", l)
        if m and m.group(1) in case_ids:
            cur = []
            chunks.append(cur)
        if cur is None:
            raise ValueError("lane pairs: code before the first case")
        cur.append(l)
    for ch in chunks:
        if ch[-1] != "OpBranch %sw_merge" or sum(1 for l in ch if "%sw_merge" in l) != 1:
            raise ValueError("lane pairs: a case does not end in one branch to the switch merge")
    L += ["%pl_d0 = OpLoad %bool %done", "%pl_b0 = OpLoad %bool %x_bar",
          "%pl_nd0 = OpLogicalNot %bool %pl_d0", "%pl_nb0 = OpLogicalNot %bool %pl_b0",
          "%pl_run0 = OpLogicalAnd %bool %pl_nd0 %pl_nb0",
          "OpSelectionMerge %pl_r0 None", "OpBranchConditional %pl_run0 %pl_g0 %pl_r0",
          "%pl_g0 = OpLabel", "%pcv = OpLoad %uint %pc", "OpSelectionMerge %sw_merge None", switch]
    for ch in chunks:
        lab = ch[0].split()[0]
        a = slot(ch, 0)
        b = slot(ch, 1)
        L += a[:-1] + ["OpBranch " + lab + SUFFIX] + b[:-1] + ["OpBranch %sw_merge"]
    L += ["%sw_default = OpLabel", "OpStore %done %true", "OpStore %done" + SUFFIX + " %true", "OpBranch %sw_merge",
          "%sw_merge = OpLabel", "OpBranch %pl_r0", "%pl_r0 = OpLabel"]
    for s in (0, 1):
        sl = SUFFIX if s else ""
        L += [f"%pl_it{s} = OpLoad %uint %x_it{sl}", f"%pl_itn{s} = OpIAdd %uint %pl_it{s} {c(1)}",
              f"OpStore %x_it{sl} %pl_itn{s}", f"OpStore %x_chain{sl} %false"]
    L += [f"OpControlBarrier {c(3)} {c(3)} {c(0x948)}",
          "%pl_tv = OpLoad %uint %pl_tot", f"%pl_tn = OpIAdd %uint %pl_tv {c(1)}", "OpStore %pl_tot %pl_tn",
          f"%pl_over = OpUGreaterThanEqual %bool %pl_tn {c(CAP)}"]
    for s in (0, 1):
        sl = SUFFIX if s else ""
        L += [f"%pl_e{s} = OpLoad %bool %done{sl}", f"%pl_ef{s} = OpLogicalOr %bool %pl_e{s} %pl_over",
              f"OpStore %done{sl} %pl_ef{s}", f"%pl_eb{s} = OpLoad %bool %x_bar{sl}",
              f"%pl_en{s} = OpLogicalNot %bool %pl_ef{s}", f"%pl_enb{s} = OpLogicalNot %bool %pl_eb{s}",
              f"%pl_ew{s} = OpLogicalAnd %bool %pl_en{s} %pl_enb{s}"]
    L += ["%pl_w01 = OpLogicalOr %bool %pl_ew0 %pl_ew1",
          f"%pl_any = OpGroupNonUniformAny %bool {c(3)} %pl_w01",
          "OpBranch %pl_ic", "%pl_ic = OpLabel", "OpBranchConditional %pl_any %pl_ih %pl_ix", "%pl_ix = OpLabel"]
    if has_bar:
        for s in (0, 1):
            sl = SUFFIX if s else ""
            L += [f"%pl_fd{s} = OpLoad %bool %done{sl}", f"%pl_fb{s} = OpLoad %bool %x_bar{sl}",
                  f"%pl_fnd{s} = OpLogicalNot %bool %pl_fd{s}", f"%pl_fnb{s} = OpLogicalNot %bool %pl_fb{s}",
                  f"%pl_fw{s} = OpLogicalAnd %bool %pl_fnd{s} %pl_fnb{s}",
                  f"%pl_c0{s} = OpSelect %uint %pl_fnd{s} {c(1)} {c(0)}", f"%pl_c1{s} = OpSelect %uint %pl_fw{s} {c(1)} {c(0)}"]
        L += ["%pl_c0 = OpIAdd %uint %pl_c00 %pl_c01", "%pl_c1 = OpIAdd %uint %pl_c10 %pl_c11",
              f"%pl_os = OpUMod %uint %pl_otv {c(3)}", f"%pl_os0 = OpIMul %uint %pl_os {c(2)}",
              f"%pl_os1 = OpIAdd %uint %pl_os0 {c(x_sched)}", f"%pl_os2 = OpIAdd %uint %pl_os1 {c(1)}",
              "%pl_op0 = OpAccessChain %_ptr_WG_uint_x %x_buf %pl_os1", "%pl_op1 = OpAccessChain %_ptr_WG_uint_x %x_buf %pl_os2",
              f"%pl_oa0 = OpAtomicIAdd %uint %pl_op0 {c(2)} {c(0)} %pl_c0",
              f"%pl_oa1 = OpAtomicIAdd %uint %pl_op1 {c(2)} {c(0)} %pl_c1",
              "OpBranch %pl_oc", "%pl_oc = OpLabel", f"OpControlBarrier {c(2)} {c(2)} {c(0x948)}",
              "%pl_or0 = OpLoad %uint %pl_op0", "%pl_or1 = OpLoad %uint %pl_op1",
              f"%pl_rel = OpIEqual %bool %pl_or1 {c(0)}", "%pl_nrel = OpLogicalNot %bool %pl_rel"]
        for s in (0, 1):
            sl = SUFFIX if s else ""
            L += [f"%pl_xb{s} = OpLoad %bool %x_bar{sl}", f"%pl_xb2{s} = OpLogicalAnd %bool %pl_xb{s} %pl_nrel",
                  f"OpStore %x_bar{sl} %pl_xb2{s}"]
        L += [f"%pl_ot1 = OpIAdd %uint %pl_otv {c(1)}", "OpStore %pl_ot %pl_ot1",
              f"%pl_fin = OpIEqual %bool %pl_or0 {c(0)}", "OpBranchConditional %pl_fin %pl_ox %pl_oh", "%pl_ox = OpLabel"]
    else:
        # No segment sets %x_bar (its only producer is s_barrier, rdna2spirv.py:8840), so no lane can be
        # waiting at a barrier: the counts are all zero, %pl_fin is always true, and the round-end workgroup
        # rendezvous can only cost time. The loop already leaves on the subgroup vote at %pl_ic.
        L += ["OpBranch %pl_ox", "%pl_ox = OpLabel"]
    L += epi_shared + slot(epi_slot, 0) + slot(epi_slot, 1)
    new_fn = fn[:2] + L
    new_out = head + new_fn
    g.lane_pairs = {"threads": threads, "lanes": lanes, "cases": len(cases.split()) // 2,
                    "round_barrier": has_bar}
    return new_out, [], "\n".join(("         " + l if " = OpLabel" not in l else l) for l in epi_end) + "\n"
