import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from gymnasium.utils.env_checker import check_env

from boards import TrainingEnv, generate, partition
from dqn import QNet, masked_values
from environment import CENTER, Mines
from evaluate import evaluate, read_boards
from policies import Baseline


class Rules(unittest.TestCase):
    def test_gym(self):
        check_env(Mines(), skip_render_check=True)
        check_env(TrainingEnv(), skip_render_check=True)

    def test_flood_win(self):
        env = Mines(bonus=.01)
        mines = list(range(9)) + [9]
        obs, info = env.reset(options={"layout":mines})
        self.assertTrue((obs[...,0] == 1).all())
        self.assertTrue(info["action_mask"].all())
        obs, reward, end, timeout, info = env.step(80)
        self.assertEqual(info["new_safe"],71)
        self.assertTrue(info["won"] and end and not timeout)
        self.assertAlmostEqual(reward,1.71)
        self.assertTrue((obs.sum(-1)==1).all())
        self.assertEqual(obs[1,1].argmax(),5)  # four adjacent mines
        self.assertEqual(set(np.flatnonzero(info["action_mask"])),set(mines))

    def test_loss_and_illegal(self):
        mines = list(range(10))
        env = Mines(cap=3)
        env.reset(options={"layout":mines})
        obs, reward, end, _, info = env.step(10)
        self.assertEqual((reward,end,info["new_safe"]),(0.,False,1))
        again, reward, _, _, info = env.step(10)
        np.testing.assert_array_equal(obs,again)
        self.assertLess(reward,0)
        self.assertEqual(info["new_safe"],0)
        _, _, end, timeout, _ = env.step(10)
        self.assertTrue(timeout and not end)
        env.reset(options={"layout":mines})
        env.step(10)
        obs, reward, end, timeout, info = env.step(0)
        self.assertEqual((reward,end,timeout,info["won"]),(-1.,True,False,False))
        self.assertTrue(info["action_mask"][0])
        self.assertEqual(obs[0,0,0],1)

    def test_first_click_and_seed(self):
        for i in range(81):
            env = Mines()
            observations=[]
            for _ in range(2):
                env.reset(seed=1234)
                obs, _, _, _, info=env.step(i)
                self.assertGreater(info["safe"],0)
                observations.append(obs)
            np.testing.assert_equal(*observations)

    def test_visible_only(self):
        env = Mines()
        first = list(range(10))
        for mines in [first, first[:-1]+[80]]:
            env.reset(options={"layout":mines})
            obs, _, _, _, info = env.step(13)
            if mines == first:
                previous = obs,info["action_mask"]
            else:
                np.testing.assert_equal(obs,previous[0])
                np.testing.assert_equal(info["action_mask"],previous[1])

    def test_mask(self):
        q = torch.tensor([[8.,-2.,1.]])
        mask = torch.tensor([[False,True,True]])
        self.assertEqual(masked_values(q,mask).max().item(),1.)
        obs, _ = Mines().reset()
        net = QNet()
        legal = np.zeros(81,dtype=bool)
        legal[17]=True
        self.assertEqual(net.act(obs,legal),17)
        self.assertEqual(Baseline("random",1).act(obs,legal),17)

    def test_fixed_boards_and_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"boards.json"
            generate(path,"test",8)
            a = read_boards(path)
            generate(path,"test",8)
            self.assertEqual(a,read_boards(path))
            self.assertTrue(all(partition(b["mines"])=="test" and CENTER not in b["mines"] for b in a))
            for policy in ["random","deduction"]:
                measures = lambda: [{k:v for k,v in r.items() if k!="seconds"}
                                    for r in evaluate(policy,a)]
                self.assertEqual(measures(),measures())
            generate(path,"validation",8)
            self.assertTrue(all(partition(b["mines"])=="validation" for b in read_boards(path)))

    def test_demo_can_save_gif(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            boards = [{"seed": 1, "mines": list(range(30, 40))}]
            path = Path(directory) / "demo.gif"
            evaluate("deduction", boards, video_path=path)
            with Image.open(path) as gif:
                self.assertEqual(gif.format, "GIF")
                self.assertGreater(gif.n_frames, 1)


if __name__ == "__main__":
    unittest.main()
