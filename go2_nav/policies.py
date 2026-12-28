"""Recurrent policy with a faster pass over whole sequences."""

import torch
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy


class FastLstmPolicy(RecurrentActorCriticPolicy):
    """LSTM policy that resets the state once when only the first step needs it.

    Training sequences are cut at episode starts, so a start can only be their first
    step. The library then loops over single steps, which gives the same result slowly.
    """

    @staticmethod
    def _process_sequence(features, lstm_states, episode_starts, lstm):
        n_seq = lstm_states[0].shape[1]
        starts = episode_starts.reshape((n_seq, -1))
        if torch.any(starts[:, 1:] != 0.0):
            return RecurrentActorCriticPolicy._process_sequence(
                features, lstm_states, episode_starts, lstm
            )
        keep = (1.0 - starts[:, 0]).view(1, n_seq, 1)
        sequence = features.reshape((n_seq, -1, lstm.input_size)).swapaxes(0, 1)
        output, states = lstm(sequence, (keep * lstm_states[0], keep * lstm_states[1]))
        return torch.flatten(output.transpose(0, 1), start_dim=0, end_dim=1), states
