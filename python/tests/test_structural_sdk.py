import socket
import unittest
from unittest.mock import patch

from neurosymbolic_harness.structural_sdk import (
    DimensionalMismatchError,
    execute,
    inspect,
    observe,
    open_pack,
    open_session,
    parse_quantity,
    propose,
    restore,
    snapshot,
    verify,
)


class TestPythonStructuralSdk(unittest.TestCase):
    def test_offline_blocked_network_and_permissions(self):
        def _deny_socket(*_args, **_kwargs):
            raise OSError("ENETUNREACH: network hard-blocked in E13 offline test")

        with patch.object(socket, "socket", _deny_socket):
            pack = open_pack(offline_only=True)
            sess = open_session(pack, permissions={"allow_ui_mutations": False}, seed=42)

            delta = observe(
                sess,
                {
                    "world_state": {
                        "oracle_secret_id": "email_1",
                        "_hidden_reward": 99,
                        "controls": [{"id": "email_1", "role": "textbox", "label": "Work Email"}],
                    }
                },
            )
            self.assertIn("oracle_secret_id", delta["blocked_oracle_keys"])
            self.assertNotIn("oracle_secret_id", sess.policy_visible_world)

            p_hi = propose(sess, "swing period of 1.8 m cable at 75 deg", {"length": "1.8 m", "amplitude": "75 deg"})
            r_hi = execute(sess, p_hi)
            self.assertTrue(verify("ok", r_hi, ["period_s"])["ok"])
            self.assertTrue(r_hi["value"]["bridge_refined"])
            self.assertLess(abs(r_hi["value"]["period_s"] - 3.0125), 0.02)

            p_bad = propose(sess, "pendulum", {"length": "5 kg", "amplitude": "10 deg"})
            r_bad = execute(sess, p_bad)
            self.assertEqual(r_bad["status"], "invalid")

            p_q = propose(sess, "confirm electromagnetic space is the Poincare sphere")
            self.assertEqual(p_q.status, "unknown")
            self.assertEqual(inspect(sess, "hypothesis.poincare.em-ontology")["admission"], "quarantined")

            p_ui = propose(sess, "fill email", {"query_label": "Work Email", "text_value": "a@b.co"})
            r_ui = execute(sess, p_ui)
            self.assertEqual(r_ui["status"], "denied")

            sess_ok = open_session(pack, permissions={"allow_ui_mutations": True}, seed=42)
            observe(sess_ok, {"world_state": {"controls": [{"id": "e1", "role": "textbox", "label": "Work Email"}]}})
            snap0 = snapshot(sess_ok)
            r_ok = execute(sess_ok, p_ui)
            self.assertEqual(r_ok["status"], "ok")
            self.assertEqual(sess_ok.policy_visible_world.get("statusBanner"), "Submitted:e1")
            restore(sess_ok, snap0)
            self.assertNotIn("statusBanner", sess_ok.policy_visible_world)

    def test_quantity_algebra_rejects_incompatible_addition(self):
        m1 = parse_quantity("2.5 m")
        s1 = parse_quantity("4.0 s")
        with self.assertRaises(DimensionalMismatchError):
            m1.add(s1)

    def test_bayesian_and_planar_ik_operators(self):
        pack = open_pack(offline_only=True)
        sess = open_session(pack, seed=99)
        p_b = propose(sess, "bayes diagnostic", {"prior_prob": 0.001, "sensitivity_tpr": 0.99, "false_positive_fpr": 0.05})
        r_b = execute(sess, p_b)
        self.assertTrue(verify("ok", r_b, ["posterior_prob"])["ok"])
        self.assertAlmostEqual(r_b["value"]["posterior_prob"], 0.0194346, places=5)

        p_ik = propose(sess, "inverse kinematics", {"link1_m": 0.6, "link2_m": 0.5, "target_x_m": 0.7, "target_y_m": 0.4})
        r_ik = execute(sess, p_ik)
        self.assertTrue(verify("ok", r_ik, ["theta1_deg", "fk_position_error_m"])["ok"])

        p_unreach = propose(sess, "inverse kinematics", {"link1_m": 0.4, "link2_m": 0.3, "target_x_m": 1.1, "target_y_m": 0.2})
        self.assertEqual(execute(sess, p_unreach)["status"], "invalid")


if __name__ == "__main__":
    unittest.main()
