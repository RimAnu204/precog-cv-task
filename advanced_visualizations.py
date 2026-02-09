import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Tuple, Optional, Dict, Union

# ═══════════════════════════════════════════════════════════════════
# 1. Feature Visualization (Optimization / Dream)
# ═══════════════════════════════════════════════════════════════════

class FeatureOptimizer:
    """
    Handles optimization-based feature visualization.
    Generates images that maximize activation of specific neurons/layers.
    Supports diversity terms to generate multiple distinct examples.
    """
    def __init__(self, model: nn.Module, device: torch.device):
        self.model = model
        self.device = device
        self.activations = {}
        self.hooks = []

    def _register_hook(self, layer_name: str):
        """Register a forward hook to capture activation of a specific layer."""
        def hook_fn(module, input, output):
            self.activations[layer_name] = output
        
        found = False
        for name, module in self.model.named_modules():
            if name == layer_name:
                self.hooks.append(module.register_forward_hook(hook_fn))
                found = True
                break
        
        if not found:
            # Check if it is 'classifier' or output layer implied
            if layer_name in ['classifier', 'output', 'fc']:
                pass # access model output directly
            else:
                print(f"❌ Layer '{layer_name}' not found!")
        return found

    def _remove_hooks(self):
        for h in self.hooks: 
            h.remove()
        self.hooks = []
        self.activations = {}

    def optimize(self, layer_name: str, channel_index: int, steps: int = 300, 
                lr: float = 0.05, noise_scale: float = 0.1, 
                batch_size: int = 1, diversity_coef: float = 0.0,
                tv_weight: float = 0.01, l2_weight: float = 0.001) -> torch.Tensor:
        """
        Optimize an input image (or batch) to maximize a specific neuron/channel.
        
        Args:
            layer_name: Name of the layer (e.g., 'conv.0' or 'output').
            channel_index: Index of the neuron or channel to maximize.
            batch_size: Number of images to generate (useful for diversity).
            diversity_coef: Penalty weight for similarity between batch items.
            tv_weight: Total variation regularization weight.
            l2_weight: L2 regularization weight.
        """
        self._remove_hooks()
        is_output = (layer_name in ['output', 'classifier', 'fc'])
        
        if not is_output:
            if not self._register_hook(layer_name):
                return None

        # Initialize random noise
        # Shape: (Batch, 3, 28, 28) - assuming MNIST/CIFAR-ish dimensions
        img_tensor = torch.randn(batch_size, 3, 28, 28, device=self.device) * noise_scale
        img_tensor.requires_grad = True
        
        optimizer = optim.Adam([img_tensor], lr=lr)
        
        for i in range(steps):
            optimizer.zero_grad()
            
            # Forward pass
            output = self.model(img_tensor)
            
            target_act = None
            
            # Determine target activation
            if is_output:
                # Maximize specific class logit
                target_act = output[:, channel_index]
            else:
                if layer_name in self.activations:
                    act = self.activations[layer_name]
                    # Conv Layer: (Batch, Channels, H, W) -> Maximize mean of channel
                    if len(act.shape) == 4:
                        target_act = act[:, channel_index, :, :].mean(dim=(1,2))
                    # Linear Layer: (Batch, Units)
                    elif len(act.shape) == 2:
                        target_act = act[:, channel_index]
            
            if target_act is None:
                break
                
            loss = -target_act.mean()
            
            # Diversity Term (maximize distance/minimize cosine similarity)
            if batch_size > 1 and diversity_coef > 0:
                flat = img_tensor.view(batch_size, -1)
                flat_norm = torch.nn.functional.normalize(flat, p=2, dim=1)
                sim_matrix = torch.mm(flat_norm, flat_norm.t())
                # Sum of off-diagonal elements (maximize diversity = minimize similarity)
                sim_loss = (sim_matrix.sum() - batch_size) / (batch_size * (batch_size - 1))
                loss += diversity_coef * sim_loss

            # Total Variation regularization (smoothness)
            if tv_weight > 0:
                diff_h = torch.mean(torch.abs(img_tensor[:, :, 1:, :] - img_tensor[:, :, :-1, :]))
                diff_w = torch.mean(torch.abs(img_tensor[:, :, :, 1:] - img_tensor[:, :, :, :-1]))
                loss += tv_weight * (diff_h + diff_w)
            
            # L2 regularization
            if l2_weight > 0:
                loss += l2_weight * torch.mean(img_tensor**2)

            loss.backward()
            optimizer.step()
            
            # Clamp to valid range
            with torch.no_grad():
                img_tensor.data = torch.clamp(img_tensor.data, 0, 1)
        
        self._remove_hooks()
        return img_tensor.detach()

    @staticmethod
    def plot_results(tensor_data: torch.Tensor, title_prefix: str = ""):
        """Helper to plot the results."""
        batch_size = tensor_data.shape[0]
        fig, axes = plt.subplots(1, batch_size, figsize=(2.5 * batch_size, 3))
        if batch_size == 1: axes = [axes]
        
        for i in range(batch_size):
            img = tensor_data[i].permute(1, 2, 0).cpu().numpy()
            img = (img - img.min()) / (img.max() - img.min() + 1e-8)
            axes[i].imshow(img)
            axes[i].set_title(f"{title_prefix} {i+1}")
            axes[i].axis('off')
        plt.tight_layout()
        plt.show()

# ═══════════════════════════════════════════════════════════════════
# 2. Dataset Search (Real Examples)
# ═══════════════════════════════════════════════════════════════════

class DatasetSearcher:
    """
    Scans a dataset to find images that maximally activate specific neurons.
    """
    def __init__(self, model: nn.Module, dataset, device: torch.device):
        self.model = model.eval()
        self.dataset = dataset
        self.device = device
        self.activations = {}
        self.hooks = []

    def _register_hook(self, layer_name):
        def hook_fn(module, input, output):
            self.activations[layer_name] = output.detach()
        
        for name, module in self.model.named_modules():
            if name == layer_name:
                self.hooks.append(module.register_forward_hook(hook_fn))
                return True
        return False

    def _remove_hooks(self):
        for h in self.hooks: h.remove()
        self.hooks = []
        self.activations = {}

    def find_top_activators(self, layer_name: str, channel_index: int, 
                           k: int = 10, limit_samples: int = 2000) -> List[Tuple[float, torch.Tensor, int]]:
        """
        Find top K images in dataset activating a specific unit.
        Returns: List of (activation_value, image_tensor, label)
        """
        self._remove_hooks()
        is_output = (layer_name in ['output', 'classifier', 'fc'])
        
        if not is_output:
            if not self._register_hook(layer_name):
                print(f"Layer {layer_name} not found")
                return []

        top_list = [] # Heap-like list of (act, img, lbl)
        
        indices = range(min(len(self.dataset), limit_samples))
        
        # Disable gradient for search
        with torch.no_grad():
            for idx in indices:
                # Flexible item unpacking
                item = self.dataset[idx]
                if len(item) == 3: 
                    img, lbl, _ = item
                else: 
                    img, lbl = item
                
                # Convert label to int if it's a tensor
                if isinstance(lbl, torch.Tensor):
                    lbl = lbl.item()
                
                # Prep input
                x = img
                if len(x.shape) == 2:  # Grayscale without channel dim
                    x = x.unsqueeze(0)
                if x.shape[0] == 1:  # Single channel, convert to 3 channels
                    x = x.repeat(3, 1, 1)
                x = x.unsqueeze(0).to(self.device)
                
                # Forward
                output = self.model(x)
                
                act_val = 0.0
                
                if is_output:
                    # Target is class logit
                    act_val = output[0, channel_index].item()
                else:
                    # Target is intermediate channel
                    if layer_name in self.activations:
                        raw_act = self.activations[layer_name]
                        # Mean over spatial dims for conv layers
                        if len(raw_act.shape) == 4:
                            act_val = raw_act[0, channel_index, :, :].mean().item()
                        else:
                            act_val = raw_act[0, channel_index].item()

                # Maintain Top K
                current_entry = (act_val, x.cpu(), lbl)
                
                if len(top_list) < k:
                    top_list.append(current_entry)
                    if len(top_list) == k: 
                        top_list.sort(key=lambda x: x[0], reverse=True)
                else:
                    if act_val > top_list[-1][0]:
                        top_list[-1] = current_entry
                        top_list.sort(key=lambda x: x[0], reverse=True)

        self._remove_hooks()
        return top_list

    def visualize_top_k(self, top_list, title_prefix=""):
        """Plot the search results."""
        k = len(top_list)
        cols = min(k, 10)
        rows = (k + 9) // 10
        
        fig, axes = plt.subplots(rows, cols, figsize=(2 * cols, 2.5 * rows))
        if rows * cols == 1: axes = np.array([axes])
        axes = axes.flatten() if isinstance(axes, np.ndarray) else [axes]
        
        for i, (act, img_wrapper, lbl) in enumerate(top_list):
            img = img_wrapper.squeeze()
            if img.shape[0] == 3: img = img.permute(1, 2, 0)
            img = img.numpy()
            img = (img - img.min()) / (img.max() - img.min() + 1e-8)
            
            axes[i].imshow(img)
            axes[i].set_title(f"Act: {act:.2f}\nLabel: {lbl}", fontsize=9)
            axes[i].axis('off')
            
        plt.suptitle(title_prefix)
        plt.tight_layout()
        plt.show()
