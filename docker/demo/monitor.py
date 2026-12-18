"""Headless monitor for the target_protection CrazySim experiment.

Records /poses (defenders, attacker, LIMO) and the mission events published by
simulation_experiment_controller, then summarises the two phases of the paper:

* ground-target protection: defenders encircle the moving LIMO
  (distance to LIMO and angular separation between defenders);
* attacker response: after /evader_detection the defenders move to the
  attacking UAV and encircle it.

Writes poses.csv and summary.txt to $DEMO_OUT (or a fresh temporary directory)
and prints "[demo] RESULT: PASS|FAIL (spacing around the moving target not checked)":
the angular spacing around the moving LIMO is reported but is not part of the
PASS criterion.
"""
import math
import os
import sys
import tempfile

import numpy as np
import rclpy
from motion_capture_tracking_interfaces.msg import NamedPoseArray
from rclpy.node import Node
from rclpy.qos import QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from std_msgs.msg import Bool


class Monitor(Node):

    def __init__(self, defenders, attacker, target, duration):
        super().__init__('demo_monitor')
        self.defenders = defenders
        self.attacker = attacker
        self.target = target
        self.duration = duration
        self.t0 = self.get_clock().now()
        self.rows = []
        self.events = {}
        qos = QoSProfile(reliability=QoSReliabilityPolicy.BEST_EFFORT,
                         history=QoSHistoryPolicy.KEEP_LAST, depth=10)
        self.create_subscription(NamedPoseArray, '/poses', self._poses, qos)
        for topic in ('defenders_takeoff', 'evader_takeoff', 'encircle',
                      'start_limo', 'evade', 'evader_detection', 'landing'):
            self.create_subscription(
                Bool, '/' + topic,
                lambda msg, name=topic: self._event(name, msg), 10)
        self.create_timer(10.0, self._progress)

    def now(self):
        return (self.get_clock().now() - self.t0).nanoseconds * 1e-9

    def _event(self, name, msg):
        if name not in self.events and msg.data:
            self.events[name] = self.now()
            self.get_logger().info(f'[demo] event /{name} at t={self.events[name]:.1f} s')

    def _poses(self, msg):
        pos = {p.name: (p.pose.position.x, p.pose.position.y, p.pose.position.z)
               for p in msg.poses}
        names = self.defenders + [self.attacker, self.target]
        if all(n in pos for n in names):
            self.rows.append([self.now()] + [c for n in names for c in pos[n]])

    def _progress(self):
        self.get_logger().info(
            f'[demo] t={self.now():.0f} s, pose samples={len(self.rows)}, '
            f'events={sorted(self.events)}')

    def done(self):
        return self.now() >= self.duration


def phase_separations(centre, points):
    angles = sorted(math.atan2(p[1] - centre[1], p[0] - centre[0]) for p in points)
    gaps = [angles[i + 1] - angles[i] for i in range(len(angles) - 1)]
    gaps.append(2 * math.pi - (angles[-1] - angles[0]))
    return np.degrees(gaps)


def summarise(node, out_dir):
    nd = len(node.defenders)
    data = np.array(node.rows)
    lines = []
    ok = True
    if data.shape[0] < 50:
        print(f'[demo] only {data.shape[0]} pose samples on /poses')
        return False, ['no poses']
    header = ['t'] + [f'{n}_{c}' for n in node.defenders + [node.attacker, node.target]
                      for c in 'xyz']
    np.savetxt(os.path.join(out_dir, 'poses.csv'), data, delimiter=',',
               header=','.join(header), comments='', fmt='%.4f')
    t = data[:, 0]
    defs = data[:, 1:1 + 3 * nd].reshape(-1, nd, 3)
    att = data[:, 1 + 3 * nd:4 + 3 * nd]
    tgt = data[:, 4 + 3 * nd:7 + 3 * nd]
    ev = node.events
    lines.append('events (s since monitor start): ' + ', '.join(
        f'{k}={v:.1f}' for k, v in sorted(ev.items(), key=lambda kv: kv[1])))

    # Phase 1: ground-target protection
    if 'encircle' not in ev:
        lines.append('phase 1: /encircle never published')
        return False, lines
    t_end1 = min(ev.get('evader_detection', t[-1]), ev.get('evade', t[-1]) + 8.0, t[-1])
    t_start1 = min(ev['encircle'] + 10.0, t_end1 - 3.0)
    m1 = (t >= t_start1) & (t <= t_end1)
    limo_path = float(np.sum(np.linalg.norm(np.diff(tgt[:, :2], axis=0), axis=1)))
    if m1.sum() < 10:
        lines.append('phase 1: too few samples in the protection window')
        return False, lines
    dist1 = np.linalg.norm(defs[m1, :, :2] - tgt[m1, None, :2], axis=2)
    z1 = defs[m1, :, 2]
    seps = np.array([phase_separations(tgt[i, :2], defs[i, :, :2]) for i in np.where(m1)[0]])
    min_sep = float(seps.min(axis=1).mean())
    lines.append(
        f'phase 1 protection window {t_start1:.1f}-{t_end1:.1f} s: '
        f'defender-LIMO distance mean {dist1.mean():.2f} m '
        f'(per defender {", ".join(f"{d:.2f}" for d in dist1.mean(axis=0))}), '
        f'min defender height {z1.min():.2f} m, '
        f'mean smallest angular gap {min_sep:.0f} deg (ideal {360 / nd:.0f}), '
        f'LIMO path length {limo_path:.2f} m')
    checks = {}
    if 'start_limo' in ev:
        for label, a, b in (('LIMO stationary', ev['encircle'] + 3.0, ev['start_limo']),
                            ('LIMO moving', ev['start_limo'] + 5.0, t_end1)):
            m = (t >= a) & (t <= b)
            if m.sum() < 10:
                continue
            g = np.array([phase_separations(tgt[i, :2], defs[i, :, :2]) for i in np.where(m)[0]])
            dd = np.linalg.norm(defs[m, :, :2] - tgt[m, None, :2], axis=2)
            lines.append(
                f'  {label} {a:.1f}-{b:.1f} s: distance to LIMO {dd.mean():.2f} +- {dd.std():.2f} m, '
                f'angular gaps mean min {g.min(axis=1).mean():.0f} deg / mean max '
                f'{g.max(axis=1).mean():.0f} deg, min gap > 60 deg in '
                f'{100.0 * np.mean(g.min(axis=1) > 60.0):.0f}% of samples')
            checks[label] = (dd.mean(), g.min(axis=1).mean())
    # Pass criteria: stationary target encircled at ~radius with spread phases,
    # moving target followed by airborne defenders, then convergence on the attacker.
    # Phase spacing around the moving target is reported but not required.
    stat = checks.get('LIMO stationary')
    ok &= stat is not None and 0.5 < stat[0] < 1.5 and stat[1] > 60.0
    ok &= bool(z1.min() > 0.15)
    ok &= bool(dist1.mean() < 2.0)

    # Phase 2: attacker response
    if 'evader_detection' in ev:
        m2 = t >= ev['evader_detection']
        if m2.sum() >= 10:
            dist2 = np.linalg.norm(defs[m2] - att[m2, None, :], axis=2).mean(axis=1)
            att_limo = np.linalg.norm(att[m2, :2] - tgt[m2, :2], axis=1)
            lines.append(
                f'phase 2 after detection at {ev["evader_detection"]:.1f} s: '
                f'mean defender-attacker distance start {dist2[0]:.2f} m, '
                f'min {dist2.min():.2f} m, end {dist2[-1]:.2f} m; '
                f'attacker-LIMO distance start {att_limo[0]:.2f} m, end {att_limo[-1]:.2f} m')
            ok &= bool(dist2.min() < 1.0)
        else:
            lines.append('phase 2: detection too late for analysis')
            ok = False
    else:
        lines.append('phase 2: /evader_detection not observed')
        ok = False
    return ok, lines


def main():
    duration = float(os.environ.get('DEMO_DURATION', '150'))
    out_dir = os.environ.get('DEMO_OUT') or tempfile.mkdtemp(prefix='target_protection_')
    os.makedirs(out_dir, exist_ok=True)
    defenders = os.environ.get('DEMO_DEFENDERS', 'C24,C25,C26').split(',')
    rclpy.init()
    node = Monitor(defenders, os.environ.get('DEMO_ATTACKER', 'C23'), 'LIMO', duration)
    try:
        while rclpy.ok() and not node.done():
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    ok, lines = summarise(node, out_dir)
    with open(os.path.join(out_dir, 'summary.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    for line in lines:
        print('[demo] ' + line)
    print(f'[demo] outputs in {out_dir}')
    print(f'[demo] RESULT: {"PASS" if ok else "FAIL"} '
          '(spacing around the moving target not checked)', flush=True)
    node.destroy_node()
    rclpy.try_shutdown()
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
