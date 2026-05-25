import torch
import torch.nn as nn
import math

class FlashAttention2Pytorch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool = False):
        # q: (B, Q, D), k/v: (B, K, D)
        B, Q, D = q.shape
        _, K, _ = k.shape
        datatype, device = q.dtype, q.device
        Bq, Bk = 32, 32
        O = torch.zeros(B, Q, D, dtype=datatype, device=device)
        L = torch.zeros(B, Q, dtype=datatype, device=device)
        for i in range(0, Q, Bq):
            l_i_old = torch.zeros(Bq, dtype=datatype, device=device)
            m_i_old = torch.full((Bq,), -float('inf'), dtype=datatype, device=device)
            q_i = q[:, i:i+Bq, :] # (B, Bq, D)
            o_i = torch.zeros(B, Bq, D, dtype=datatype, device=device)
            for j in range(0, K, Bk):
                k_j = k[:, j:j+Bk, :]  # (B, Bk, D)
                v_j = v[:, j:j+Bk, :]  # (B, Bk, D)
                s_i = q_i @ torch.transpose(k_j, -1, -2) / math.sqrt(D)  # (B, Bq, Bk)
                s_i_rowmax = s_i.max(dim=-1)[0]
                m_i_new = torch.maximum(m_i_old, s_i_rowmax)
                p_i = torch.exp(s_i - m_i_new.unsqueeze(-1))  # (B, Bq, Bk)
                p_i_rowsum = torch.sum(p_i, dim=-1)
                l_i_new = torch.exp(m_i_old - m_i_new) * l_i_old + p_i_rowsum
                o_i = torch.exp(m_i_old - m_i_new).unsqueeze(-1) * o_i + p_i @ v_j  # (B, Bq, D)

                m_i_old, l_i_old = m_i_new, l_i_new

            o_i = o_i / l_i_new.unsqueeze(-1)
            O[:, i:i+Bq, :] = o_i  # (B, Bq, D)
            L[:, i:i+Bq] = m_i_new + torch.log(l_i_new) # (B, Bq)

        
        # save tensor for later backward stage
        ctx.save_for_backward(L, q, k, v, O)
        ctx.is_causal = is_causal

        # return output
        return O




        