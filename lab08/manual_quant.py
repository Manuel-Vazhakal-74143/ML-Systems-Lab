import torch
import pandas as pd

def quantize_symmetric(w, num_bits, per_channel=False):
    qmax = (2 ** (num_bits - 1)) - 1
    if per_channel:
        dims = tuple(range(1, w.ndim))
        max_val = w.abs().amax(dim=dims, keepdim=True)
    else:
        max_val = w.abs().max()
    scale = torch.clamp(max_val / qmax, min=1e-8)
    q = torch.clamp(torch.round(w / scale), -qmax, qmax).to(torch.int8)
    w_hat = q.float() * scale
    mse = torch.mean((w - w_hat) ** 2).item()
    max_err = torch.max(torch.abs(w - w_hat)).item()
    return q, scale, w_hat, mse, max_err

def main():
    state_dict = torch.load('../lab07/checkpoints/teacher_model.pth', map_location='cpu', weights_only=True)
    tensor_name = 'features.3.weight'
    w = state_dict[tensor_name].float()

    print(f"Target Tensor: {tensor_name} | Shape: {tuple(w.shape)} | Elements: {w.numel():,}")
    print(f"Original Range: [{w.min().item():.6f}, {w.max().item():.6f}]\n")

    rows = []
    for bits in [8, 4, 2]:
        _, scale_t, _, mse_t, max_err_t = quantize_symmetric(w, bits, per_channel=False)
        _, scale_c, _, mse_c, max_err_c = quantize_symmetric(w, bits, per_channel=True)
        improvement = ((mse_t - mse_c) / mse_t) * 100
        rows.append({
            "Bits": bits,
            "Scheme": "Per-Tensor",
            "Scale_Count": 1,
            "MSE": f"{mse_t:.8e}",
            "Max_Abs_Err": f"{max_err_t:.6f}",
            "MSE_Reduction": "-"
        })
        rows.append({
            "Bits": bits,
            "Scheme": "Per-Channel",
            "Scale_Count": scale_c.numel(),
            "MSE": f"{mse_c:.8e}",
            "Max_Abs_Err": f"{max_err_c:.6f}",
            "MSE_Reduction": f"{improvement:.2f}%"
        })

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()