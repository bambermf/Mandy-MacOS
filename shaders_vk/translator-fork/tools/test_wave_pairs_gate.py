#!/usr/bin/env python3
"""Offline proof for wave_pairs.transform's round-end gate (translator-fork --lane-pairs).

Builds a synthetic SPIR-V text module with the shape `transform` expects (the round-loop form the
translator emits for an emulated wave64 mesh shader), runs the transform twice -- once with a
segment that sets %x_bar (an s_barrier) and once without -- and checks:

  with s_barrier   : the round-end workgroup rendezvous is emitted (atomics + scope-2 barrier)
  without          : it is not (no atomics, one scope-2 barrier left = the mesh epilogue)

Run: python3 shaders_vk/translator-fork/tools/test_wave_pairs_gate.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wave_pairs  # noqa: E402


class FakeGen:
    """The attributes transform() reads: cu(), ms["size"], x_lanes, x_sizes()."""

    def cu(self, v):
        return "%%c%d" % v

    def __init__(self, lanes=128, threads=(128, 1, 1)):
        self.ms = {"size": threads}
        self.x_lanes = lanes
        self.emulate = True
        self.stage = "ms"
        self.uses_vote = False
        self.lane_pairs = None

    def x_sizes(self):
        # waves, x_mask, x_sched, x_sink: the translator's per-lane data region and mask slots.
        waves = self.x_lanes // 64
        x_mask = 0
        x_sched = waves * 3
        x_sink = x_sched + 2 * waves
        return waves, x_mask, x_sched, x_sink


def module(barrier):
    """A synthetic round-loop mesh shader. barrier=True puts an s_barrier in the first segment."""
    bar = "OpStore %x_bar %true\n" if barrier else ""
    return (
        "; header\n"
        "OpCapability Shader\n"
        "OpMemoryModel Logical GLSL450\n"
        "%main = OpFunction %void None %fnty\n"
        "%entry = OpLabel\n"
        "%local_index = OpVariable %_ptr_Function_uint Function\n"
        "%local_id = OpVariable %_ptr_Function_uint Function\n"
        "%x_it = OpVariable %_ptr_Function_uint Function\n"
        "%x_chain = OpVariable %_ptr_Function_bool Function\n"
        "%x_bar = OpVariable %_ptr_Function_bool Function\n"
        "%x_buf = OpVariable %_ptr_Workgroup_arr Workgroup\n"
        "%done = OpVariable %_ptr_Function_bool Function\n"
        "%done_p1 = OpVariable %_ptr_Function_bool Function\n"
        "%pc = OpVariable %_ptr_Function_uint Function\n"
        "%li0 = OpLoad %uint %local_index\n"
        "%x_lane0 = OpBitwiseAnd %uint %li0 %c31\n"
        "OpBranch %loop_head\n"
        "%loop_head = OpLabel\n"
        "OpBranch %dispatch\n"
        "%dispatch = OpLabel\n"
        "%pcv = OpLoad %uint %pc\n"
        "OpSwitch %pcv %sw_default %seg0 0\n"
        "%seg0 = OpLabel\n"
        + bar +
        "OpBranch %sw_merge\n"
        "%sw_default = OpLabel\n"
        "OpBranch %sw_merge\n"
        "%sw_merge = OpLabel\n"
        "OpBranch %round_head\n"
        "%round_head = OpLabel\n"
        "OpBranch %round_tail\n"
        "%round_tail = OpLabel\n"
        "OpBranch %loop_exit\n"
        "%loop_exit = OpLabel\n"
        "OpBranch %epi\n"
        "%epi = OpLabel\n"
        "OpControlBarrier %c2 %c2 %c264\n"
        "OpSetMeshOutputsEXT %c1 %c1\n"
        "%v0 = OpLoad %uint %local_index\n"
        "OpReturn\n"
        "OpFunctionEnd\n"
        "%tail_section = OpLabel\n"
        "OpReturn\n"
    )


def run(barrier):
    g = FakeGen()
    text = module(barrier)
    lines = text.split("\n")
    out = lines
    body = lines
    # tail is the text from the mesh epilogue's first barrier, as a string.
    tail_text = "\n".join(lines[lines.index("OpControlBarrier %c2 %c2 %c264"):])
    res, _b, _t = wave_pairs.transform(g, out, body, tail_text)
    return g, "\n".join(res) if isinstance(res, list) else res


def counts(text):
    wg = sum(1 for l in text.splitlines()
             if l.strip().startswith("OpControlBarrier") and " %c2 %c2 " in l)
    atomics = sum(1 for l in text.splitlines() if "OpAtomicIAdd" in l)
    return wg, atomics


def main():
    bad = 0

    g_on, on = run(True)
    wg_on, at_on = counts(on)
    print("with s_barrier   : round_barrier=%s  scope2 barriers=%d  atomics=%d"
          % (g_on.lane_pairs["round_barrier"], wg_on, at_on))
    if not g_on.lane_pairs["round_barrier"]:
        print("  FAIL: the gate did not see the s_barrier"); bad += 1
    if at_on == 0:
        print("  FAIL: the rendezvous atomics are missing when they are needed"); bad += 1

    g_off, off = run(False)
    wg_off, at_off = counts(off)
    print("without s_barrier: round_barrier=%s  scope2 barriers=%d  atomics=%d"
          % (g_off.lane_pairs["round_barrier"], wg_off, at_off))
    if g_off.lane_pairs["round_barrier"]:
        print("  FAIL: the gate reported a barrier that is not there"); bad += 1
    if at_off != 0:
        print("  FAIL: the rendezvous atomics were emitted without an s_barrier"); bad += 1
    if wg_on != wg_off + 1:
        print("  FAIL: the gate should remove exactly one scope-2 barrier (got %d -> %d)" % (wg_on, wg_off)); bad += 1
    if at_on == at_off:
        print("  FAIL: the gate changed nothing (atomics %d both ways)" % at_on); bad += 1

    # The transform must still emit the per-round subgroup barrier (scope 3) in both forms.
    for name, txt in (("on", on), ("off", off)):
        sg = sum(1 for l in txt.splitlines() if l.strip().startswith("OpControlBarrier") and " %c3 %c3 " in l)
        if sg == 0:
            print("  FAIL: the %s form lost the subgroup barrier" % name); bad += 1

    print("\n%s" % ("PASS" if bad == 0 else "FAIL (%d)" % bad))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
