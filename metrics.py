import torch
import torch.nn.functional as F
import numpy as np
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import lpips

class EvaluationMetrics:
    def __init__(self, device='cuda'):
        self.device = device
        # Initialize LPIPS network
        self.lpips_fn = lpips.LPIPS(net='alex').to(device)

    def calculate_psnr(self, img1, img2, mask=None):
        """Calculate PSNR between two images"""
        # Convert to numpy and denormalize
        img1_np = self._tensor_to_numpy(img1)
        img2_np = self._tensor_to_numpy(img2)

        if mask is not None:
            mask_np = mask.cpu().numpy().squeeze()
            # Only calculate PSNR on masked regions
            img1_masked = img1_np * mask_np
            img2_masked = img2_np * mask_np
            return psnr(img1_masked, img2_masked, data_range=1.0)
        else:
            return psnr(img1_np, img2_np, data_range=1.0)

    def calculate_ssim(self, img1, img2, mask=None):
        """Calculate SSIM between two images"""
        img1_np = self._tensor_to_numpy(img1)
        img2_np = self._tensor_to_numpy(img2)

        if mask is not None:
            mask_np = mask.cpu().numpy().squeeze()
            # Only calculate SSIM on masked regions
            img1_masked = img1_np * mask_np
            img2_masked = img2_np * mask_np
            return ssim(img1_masked, img2_masked, multichannel=True, data_range=1.0)
        else:
            return ssim(img1_np, img2_np, multichannel=True, data_range=1.0)

    def calculate_lpips(self, img1, img2):
        """Calculate LPIPS between two images"""
        # LPIPS expects tensors in [-1, 1] range
        with torch.no_grad():
            lpips_score = self.lpips_fn(img1, img2)
        return lpips_score.item()

    def calculate_l1_loss(self, img1, img2, mask=None):
        """Calculate L1 loss"""
        if mask is not None:
            loss = F.l1_loss(img1 * mask, img2 * mask)
        else:
            loss = F.l1_loss(img1, img2)
        return loss.item()

    def calculate_l2_loss(self, img1, img2, mask=None):
        """Calculate L2 loss"""
        if mask is not None:
            loss = F.mse_loss(img1 * mask, img2 * mask)
        else:
            loss = F.mse_loss(img1, img2)
        return loss.item()

    def _tensor_to_numpy(self, tensor):
        """Convert tensor to numpy array"""
        # Denormalize from [-1, 1] to [0, 1]
        tensor = (tensor + 1) / 2
        tensor = torch.clamp(tensor, 0, 1)

        if tensor.dim() == 4:  # Remove batch dimension
            tensor = tensor[0]

        # Convert to numpy and transpose to HWC format
        numpy_array = tensor.permute(1, 2, 0).cpu().numpy()
        return numpy_array

    def evaluate_batch(self, generated, target, masks):
        """Evaluate a batch of images"""
        batch_size = generated.size(0)

        metrics = {
            'psnr': [],
            'ssim': [],
            'lpips': [],
            'l1': [],
            'l2': []
        }

        for i in range(batch_size):
            gen_img = generated[i:i+1]
            target_img = target[i:i+1]
            mask = masks[i:i+1]

            # Calculate metrics
            metrics['psnr'].append(self.calculate_psnr(target_img, gen_img, mask))
            metrics['ssim'].append(self.calculate_ssim(target_img, gen_img, mask))
            metrics['lpips'].append(self.calculate_lpips(gen_img, target_img))
            metrics['l1'].append(self.calculate_l1_loss(gen_img, target_img, mask))
            metrics['l2'].append(self.calculate_l2_loss(gen_img, target_img, mask))

        # Average metrics
        for key in metrics:
            metrics[key] = np.mean(metrics[key])

        return metrics

def calculate_metrics(generated, target, masks, device='cuda'):
    """Convenience function to calculate all metrics"""
    evaluator = EvaluationMetrics(device)
    return evaluator.evaluate_batch(generated, target, masks)
