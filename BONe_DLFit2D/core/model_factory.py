import segmentation_models_pytorch as smp

def create_model(arch: str, backbone: str, weights: str | None, in_channels: int, num_classes: int):
    if arch == 'U-Net':
        return smp.Unet(
            encoder_name=backbone,
            encoder_weights=weights,
            decoder_interpolation_mode='bilinear',
            in_channels=in_channels,
            classes=num_classes
        )
    elif arch == 'UNet++':
        return smp.UnetPlusPlus(
            encoder_name=backbone,
            encoder_weights=weights,
            decoder_interpolation_mode='bilinear',
            in_channels=in_channels,
            classes=num_classes
        )
    elif arch == 'FPN':
        return smp.FPN(
            encoder_name=backbone,
            encoder_weights=weights,
            decoder_interpolation_mode='bilinear',
            in_channels=in_channels,
            classes=num_classes
        )
    elif arch == 'PSPNet':
        return smp.PSPNet(
            encoder_name=backbone,
            encoder_weights=weights,
            in_channels=in_channels,
            classes=num_classes
        )
    elif arch == 'DeepLabV3+':
        return smp.DeepLabV3Plus(
            encoder_name=backbone,
            encoder_weights=weights,
            in_channels=in_channels,
            classes=num_classes
        )
    elif arch == 'Linknet':
        return smp.Linknet(
            encoder_name=backbone,
            encoder_weights=weights,
            in_channels=in_channels,
            classes=num_classes
        )
    elif arch == 'MAnet':
        return smp.MAnet(
            encoder_name=backbone,
            encoder_weights=weights,
            decoder_interpolation_mode='bilinear',
            in_channels=in_channels,
            classes=num_classes
        )
    elif arch == 'UPerNet':
        return smp.UPerNet(
            encoder_name=backbone,
            encoder_weights=weights,
            in_channels=in_channels,
            classes=num_classes
        )
    elif arch == 'Segformer':
        return smp.Segformer(
            encoder_name=backbone,
            encoder_weights=weights,
            in_channels=in_channels,
            classes=num_classes
        )
    else:
        raise ValueError(f'Unknown model architecture: {arch}')