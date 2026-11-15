"""One T_PIC step on tile 4. Poll every 0.5 s for up to 30 s, then restore.

Marlow firmware does not accept OC103 TEC_INIT or PID_CONFIG_SETPOINT.
This script writes the TEC PID constants, which that firmware does accept,
then clears low-power request with auto-reduction held so the TEC loop can
run without turning the lasers on.

Prints the commanded setpoint, the page-B0 read-back, and the live PIC
temperature. Restores the original PIC setpoint and the low-power bits.
"""

import time

from cmis_host.protocol.oc103 import Lt8722Module

import clm_experiments as exp

TILE_INDEX = 4
STEP_C = -0.25
POLL_S = 0.5
TIMEOUT_S = 30
TOLERANCE_C = 0.1
PID_PERIOD_MS = 10
KP = -1.0
KI = -0.15
KD = 0.0


def configure_tec_pid(tile, module):
    """Write TEC PID constants and print the read-back. Marlow supports this."""
    name = module.name
    before = tile.pid_config_read_constants(module)
    print(
        f"TEC {name} PID before: period {before[0]} ms, "
        f"Kp={before[1]:g} Ki={before[2]:g} Kd={before[3]:g}"
    )
    tile.pid_config_constants(module, KP, KI, KD, PID_PERIOD_MS)
    after = tile.pid_config_read_constants(module)
    print(
        f"TEC {name} PID after:  period {after[0]} ms, "
        f"Kp={after[1]:g} Ki={after[2]:g} Kd={after[3]:g}"
    )


def enable_tecs(tile):
    """Leave low power while auto-reduction stays on, so the TECs run."""
    low_power = bool(tile.read_low_pwr_req_s())
    auto_reduction = bool(tile.read_autoreduction_s())
    temp_lock = bool(tile.read_temp_lock_complete())
    print(
        f"before enable: low power request {low_power}, "
        f"auto-reduction {auto_reduction}, temp lock {temp_lock}"
    )
    tile.write_autoreduction_s(True)
    tile.write_low_pwr_req_s(False)
    print("TEC enable: auto-reduction on, low power request cleared")
    return low_power, auto_reduction


def main():
    cfg = exp.load_config()
    tb, _tile = exp.connect_testboard(cfg)
    tile = exp.ensure_tile_ready(tb, TILE_INDEX)
    original = float(tile.read_pic_tec_setpoint())
    measured0 = float(tile.read_temp_pic())
    prior_low_power = None
    prior_auto_reduction = None
    reached = False
    print(
        f"tile {TILE_INDEX}: measured {measured0:.3f} C, "
        f"setpoint now {original:.3f} C"
    )
    try:
        try:
            fault = tile.read_custom_fault()
            print(f"custom fault: {fault.name}")
        except Exception as exc:
            print(f"custom fault read failed: {exc}")
        configure_tec_pid(tile, Lt8722Module.PIC)
        configure_tec_pid(tile, Lt8722Module.MUX)
        prior_low_power, prior_auto_reduction = enable_tecs(tile)
        measured0 = float(tile.read_temp_pic())
        if abs(measured0 - original) > 1.0:
            commanded = original
            print(
                f"measured {measured0:.3f} C is more than 1 C from the setpoint. "
                f"Command the existing setpoint {commanded:.3f} C instead of a 0.25 C step."
            )
        else:
            commanded = measured0 + STEP_C
            print(
                f"command {commanded:.3f} C ({STEP_C:+.2f} C from {measured0:.3f} C)"
            )
        tile.write_pic_tec_setpoint(commanded)
        print(f"poll {POLL_S:g} s, give up after {TIMEOUT_S:g} s")
        started = time.monotonic()
        deadline = started + TIMEOUT_S
        while True:
            setpoint = float(tile.read_pic_tec_setpoint())
            measured = float(tile.read_temp_pic())
            elapsed = time.monotonic() - started
            error = measured - commanded
            print(
                f"{elapsed:5.1f}s  commanded {commanded:.3f}  "
                f"read-back {setpoint:.3f}  measured {measured:.3f}  "
                f"error {error:+.3f}"
            )
            if abs(error) <= TOLERANCE_C:
                reached = True
                break
            if time.monotonic() >= deadline:
                break
            time.sleep(POLL_S)
    finally:
        try:
            tile.write_pic_tec_setpoint(original)
            restored = float(tile.read_pic_tec_setpoint())
            print(f"setpoint restored: {restored:.3f} C (was {original:.3f} C)")
        except Exception as exc:
            print(f"WARNING: could not restore PIC setpoint: {exc}")
        try:
            if prior_low_power is not None:
                tile.write_low_pwr_req_s(prior_low_power)
                tile.write_autoreduction_s(prior_auto_reduction)
                print(
                    f"low power request restored {prior_low_power}, "
                    f"auto-reduction restored {prior_auto_reduction}"
                )
        except Exception as exc:
            print(f"WARNING: could not restore low power bits: {exc}")
        try:
            exp.mca.shut_down_test_board_nicely(tb)
        except Exception as exc:
            print(f"WARNING: testboard shutdown failed: {exc}")
    print("REACHED" if reached else "NOT REACHED")
    return 0 if reached else 1


if __name__ == "__main__":
    raise SystemExit(main())
