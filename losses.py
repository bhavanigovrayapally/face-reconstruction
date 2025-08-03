import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

class PerceptualLoss(nn.Module):
    def __init__(self):
        super(PerceptualLoss, self).__init__()
        vgg = models.vgg16(pretrained=True).features
        self.feature_extractor = nn.Sequential(*list(vgg.children())[:16])  # Up to relu3_3
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        self.feature_extractor.eval()

    def forward(self, pred, target):
        pred_features = self.feature_extractor(pred)
        target_features = self.feature_extractor(target)
        return F.mse_loss(pred_features, target_features)

class StyleLoss(nn.Module):
    def __init__(self):
        super(StyleLoss, self).__init__()
        vgg = models.vgg16(pretrained=True).features
        self.feature_extractor = nn.Sequential(*list(vgg.children())[:16])
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        self.feature_extractor.eval()

    def gram_matrix(self, x):
        batch_size, channels, height, width = x.size()
        features = x.view(batch_size, channels, height * width)
        gram = torch.bmm(features, features.transpose(1, 2))
        return gram / (channels * height * width)

    def forward(self, pred, target):
        pred_features = self.feature_extractor(pred)
        target_features = self.feature_extractor(target)

        pred_gram = self.gram_matrix(pred_features)
        target_gram = self.gram_matrix(target_features)

        return F.mse_loss(pred_gram, target_gram)

class TotalVariationLoss(nn.Module):
    def __init__(self):
        super(TotalVariationLoss, self).__init__()

    def forward(self, x):
        batch_size, channels, height, width = x.size()
        tv_h = torch.pow(x[:, :, 1:, :] - x[:, :, :-1, :], 2).sum()
        tv_w = torch.pow(x[:, :, :, 1:] - x[:, :, :, :-1], 2).sum()
        return (tv_h + tv_w) / (batch_size * channels * height * width)

class CombinedLoss(nn.Module):
    def __init__(self, config):
        super(CombinedLoss, self).__init__()
        self.config = config

        # Loss components
        self.l1_loss = nn.L1Loss()
        self.mse_loss = nn.MSELoss()
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.perceptual_loss = PerceptualLoss()
        self.style_loss = StyleLoss()
        self.tv_loss = TotalVariationLoss()

    def adversarial_loss_g(self, fake_global, fake_local):
        # Generator wants discriminator to classify fake as real
        loss_global = self.bce_loss(fake_global, torch.ones_like(fake_global))
        loss_local = self.bce_loss(fake_local, torch.ones_like(fake_local))
        return loss_global + loss_local

    def adversarial_loss_d(self, real_global, real_local, fake_global, fake_local):
        # Discriminator wants to classify real as real and fake as fake
        loss_real_global = self.bce_loss(real_global, torch.ones_like(real_global))
        loss_real_local = self.bce_loss(real_local, torch.ones_like(real_local))
        loss_fake_global = self.bce_loss(fake_global, torch.zeros_like(fake_global))
        loss_fake_local = self.bce_loss(fake_local, torch.zeros_like(fake_local))

        return (loss_real_global + loss_real_local + loss_fake_global + loss_fake_local) * 0.5

    def generator_loss(self, generated, target, masked_input, mask, discriminator):
        # Adversarial loss
        fake_global, fake_local = discriminator(generated)
        adv_loss = self.adversarial_loss_g(fake_global, fake_local)

        # Reconstruction loss (only on masked regions)
        recon_loss = self.l1_loss(generated * mask, target * mask)

        # Perceptual loss
        perc_loss = self.perceptual_loss(generated, target)

        # Style loss
        style_loss = self.style_loss(generated, target)

        # Total variation loss
        tv_loss = self.tv_loss(generated * mask)

        # Combine losses
        total_loss = (self.config.LAMBDA_ADV * adv_loss +
                     self.config.LAMBDA_L1 * recon_loss +
                     self.config.LAMBDA_PERC * perc_loss +
                     self.config.LAMBDA_STYLE * style_loss +
                     self.config.LAMBDA_TV * tv_loss)

        return total_loss

    def discriminator_loss(self, generated, target, discriminator):
        # Real images
        real_global, real_local = discriminator(target)

        # Fake images
        fake_global, fake_local = discriminator(generated)

        # Adversarial loss
        d_loss = self.adversarial_loss_d(real_global, real_local, fake_global, fake_local)

        return d_loss
