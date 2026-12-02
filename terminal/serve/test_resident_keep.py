"""keep_resident_copy (serve/resident_keep.py): the engine gets STRATA_RESIDENT_MEMFD only when the setting is on, every
start of the same server gets the same memfd, and the default environment is untouched."""
import os
import sys
import unittest

from serve import resident_keep as rk


class ResidentKeep(unittest.TestCase):
    def tearDown(self):
        rk.reset_for_tests()

    def test_off_by_default_the_environment_is_untouched(self):
        env = {"A": "1"}
        self.assertEqual(rk.apply({}, env, environ={}), "")
        self.assertEqual(env, {"A": "1"})
        self.assertIsNone(rk._fd)

    def test_the_config_key_false_wins_over_the_environment(self):
        env = {}
        self.assertEqual(rk.apply({"keep_resident_copy": False}, env, environ={rk.ENV: "1"}), "")
        self.assertNotIn(rk.ENGINE_ENV, env)

    def test_only_true_turns_it_on(self):
        for v in ("yes", 1, "true"):
            env = {}
            rk.apply({"keep_resident_copy": v}, env, environ={})
            self.assertNotIn(rk.ENGINE_ENV, env, v)

    def test_not_on_other_systems(self):
        env = {}
        note = rk.apply({"keep_resident_copy": True}, env, environ={}, platform="win32")
        self.assertNotIn(rk.ENGINE_ENV, env)
        self.assertIn("Linux only", note)

    def test_a_memfd_that_cannot_be_made_is_said_and_skipped(self):
        def refuse(name, flags):
            raise OSError("no")
        env = {}
        note = rk.apply({"keep_resident_copy": True}, env, environ={}, platform="linux", make=refuse)
        self.assertNotIn(rk.ENGINE_ENV, env)
        self.assertIn("no memfd", note)

    @unittest.skipUnless(sys.platform.startswith("linux") and hasattr(os, "memfd_create"), "Linux memfd")
    def test_on_every_start_gets_the_same_memfd(self):
        env1, env2 = {}, {}
        note = rk.apply({"keep_resident_copy": True}, env1, environ={})
        self.assertIn("gives back the card but not that RAM", note)
        rk.apply({}, env2, environ={rk.ENV: "1"})          # the environment's switch works too
        self.assertEqual(env1[rk.ENGINE_ENV], env2[rk.ENGINE_ENV])
        path = env1[rk.ENGINE_ENV]
        self.assertEqual(path, f"/proc/{os.getpid()}/fd/{rk._fd}")
        self.assertTrue(os.readlink(path).startswith("/memfd:strata-resident-copy"))
        fd = os.open(path, os.O_RDWR)                     # what the engine does: an open of its own
        try:
            os.ftruncate(fd, 4096)
            self.assertEqual(os.fstat(rk._fd).st_size, 4096)
        finally:
            os.close(fd)


if __name__ == "__main__":
    unittest.main()
