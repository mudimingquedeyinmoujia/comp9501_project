import torch
import matplotlib.pyplot as plt

def calc_masked_distribution_metrics(A: torch.Tensor, C: torch.Tensor) -> dict:

    assert A.shape == C.shape, "Tensor shape A and C must match"
    
    valid_C = C[A].float()

    if valid_C.numel() == 0:
        nan = float('nan')
        return {
            "mean": nan, "std": nan,
            "quantile_25": nan, "median": nan, "quantile_75": nan,
            "skewness": nan, "kurtosis": nan,
            "prop_less_0_1": nan, "prop_greater_0_9": nan
        }
        

    mean_val = valid_C.mean()
    

    if valid_C.numel() == 1:
        std_val = torch.tensor(0.0, device=valid_C.device)
    else:
        std_val = valid_C.std(unbiased=True) 

    q_tensor = torch.tensor([0.25, 0.5, 0.75], device=valid_C.device)
    quantiles = torch.quantile(valid_C, q_tensor)
    

    centered_C = valid_C - mean_val

    std_clamped = torch.clamp(std_val, min=1e-8)
    
    skewness = (centered_C ** 3).mean() / (std_clamped ** 3)
    kurtosis = (centered_C ** 4).mean() / (std_clamped ** 4) - 3
    
    prop_less_0_1 = (valid_C < 0.1).float().mean()
    prop_greater_0_9 = (valid_C > 0.9).float().mean()
    
    return {
        "mean": mean_val.item(),
        "std": std_val.item(),
        "quantile_25": quantiles[0].item(),
        "median": quantiles[1].item(),
        "quantile_75": quantiles[2].item(),
        "skewness": skewness.item(),
        "kurtosis": kurtosis.item(),
        "prop_less_0_1": prop_less_0_1.item(),
        "prop_greater_0_9": prop_greater_0_9.item()
    }

def calc_true_proportion(A: torch.Tensor, B: torch.Tensor) -> float:

    assert A.shape == B.shape, "Tensor shape A and B must match"

    a_true_count = A.sum().item()

    if a_true_count == 0:
        return 0.0
    
    both_true_count = (A & B).sum().item()

    proportion = both_true_count / a_true_count
    
    return proportion


def sharpen_tensor(tensor, method='power', gamma=20.0, threshold=0.9):

    if method == 'power':
        #  y = x^gamma
        return torch.pow(tensor, gamma)
        
    elif method == 'linear':
        # y = max(0, (x - t) / (1 - t))
        shifted = (tensor - threshold) / (1.0 - threshold)
        return torch.clamp(shifted, min=0.0, max=1.0)
        
    else:
        raise ValueError("unsupported method, please choose 'power' or 'linear'")


def field_normalize(tensor):
    """
    mapping [1/3, 1] to [0, 1]
    """
    # y = (3x - 1) / 2
    normalized = (3.0 * tensor - 1.0) / 2.0
    return torch.clamp(normalized, min=0.0, max=1.0)

def field_denormalize(tensor):
    """
    mapping [0, 1] to [1/3, 1]。
    """
    tensor_clipped = torch.clamp(tensor, min=0.0, max=1.0)
    
    # x = (2y + 1) / 3
    denormalized = (2.0 * tensor_clipped + 1.0) / 3.0
    
    return denormalized

def plot_tensor_distribution_no_zeros(tensor, save_path="tensor_distribution.png", bins=50):

    tensor_np = tensor.detach().cpu().numpy()
    
    if len(tensor_np.shape) != 2 or tensor_np.shape[1] != 3:
        raise ValueError(f"Tensor 形状应为 (N, 3)，但得到了 {tensor_np.shape}")
        
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    colors = ['#ff9999', '#66b3ff', '#99ff99']
    titles = ['Dim 0 (Zeros Removed)', 'Dim 1 (Zeros Removed)', 'Dim 2 (Zeros Removed)']
    
    for i in range(3):

        data = tensor_np[:, i]
        
        # filter value = 0
        data_filtered = data[data != 0] 
        
        axes[i].hist(data_filtered, bins=bins, range=(0, 1), color=colors[i], edgecolor='black', alpha=0.8)
        axes[i].set_title(titles[i], fontsize=14)
        axes[i].set_xlabel('Value', fontsize=12)
        axes[i].set_ylabel('Frequency', fontsize=12)
        axes[i].set_xlim(0, 1)
        axes[i].grid(axis='y', linestyle='--', alpha=0.7)
        
        zero_count = len(data) - len(data_filtered)
        axes[i].text(0.5, 0.9, f"Filtered 0s: {zero_count}", 
                     transform=axes[i].transAxes, ha='center', fontsize=10, 
                     bbox=dict(facecolor='white', alpha=0.5, edgecolor='none'))
    
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.close()
    
    print(f"Tensor value distribution: {save_path}")


if __name__ == "__main__":

    N = 10000
    dummy_tensor = torch.rand((N, 3))
    
    # debug bdf value distribution
    dummy_tensor[:2000, 0] = 0.0
    dummy_tensor[:500, 1] = 0.0
    dummy_tensor[:100, 2] = 0.0
    
    plot_tensor_distribution_no_zeros(dummy_tensor, save_path="test_distribution_no_zeros.png")
