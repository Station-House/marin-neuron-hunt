"""Independent clean forward pass for steering audits."""

import torch

from runner.model import BATCH


@torch.no_grad()
def independent_logprobs(m, rows, count, tokens):
    """Repeat clean batches without runner hooks, matching even a partial batch's padding."""
    pad = m.tok.pad_token_id if m.tok.pad_token_id is not None else m.tok.eos_token_id
    values = []
    for start in range(0, count, BATCH):
        # The final clean batch can include edited rows. Reuse their IDs only.
        part = rows[start:start + BATCH]
        seqs = [torch.tensor(row.ids, device=m.device) for row in part]
        ids = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=pad)
        lengths = torch.tensor([len(row.ids) for row in part], device=m.device)
        mask = torch.arange(ids.size(1), device=m.device)[None, :] < lengths[:, None]
        logits = m.model(input_ids=ids, attention_mask=mask.long()).logits
        positions = [row.pos for row in part]
        selected = logits[range(len(part)), positions].float()
        values.append(selected.log_softmax(-1)[:, tokens].cpu().double())
        del logits, selected
    return torch.cat(values)[:count].numpy()
