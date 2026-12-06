"""`cegar/sampling.py`: real self-play never yields a state with more than
`MAX_SLICE_PIECES` pieces (the filter condition), every sampled state is
`valid_state`, and sampling is deterministic given its episode seeds."""

import unittest

from cegar.board import popcount32, valid_state
from cegar.sampling import MAX_SLICE_PIECES, sample_six_piece_states, self_play_episode


class SamplingTest(unittest.TestCase):
    def test_self_play_episode_only_yields_states_at_or_under_the_ceiling(self) -> None:
        states = self_play_episode(seed=1, max_plies=300)
        for s in states:
            self.assertLessEqual(popcount32(s.black_men | s.white_men), MAX_SLICE_PIECES)
            self.assertTrue(valid_state(s))

    def test_sample_six_piece_states_is_deterministic(self) -> None:
        a = sample_six_piece_states(num_episodes=20)
        b = sample_six_piece_states(num_episodes=20)
        self.assertEqual(set(a), set(b))

    def test_more_episodes_never_shrinks_the_sample(self) -> None:
        small = set(sample_six_piece_states(num_episodes=10))
        larger = set(sample_six_piece_states(num_episodes=40))
        self.assertLessEqual(small, larger)


if __name__ == "__main__":
    unittest.main()
