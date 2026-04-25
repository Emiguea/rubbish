import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

from train_config import train_config


class ViewEncoder(nn.Module):
    def __init__(self, input_channels=3, backbone_name='resnet50', pretrained=True, freeze_backbone=True):
        super(ViewEncoder, self).__init__()
        
        self.input_channels = input_channels
        self.backbone_name = backbone_name
        self.pretrained = pretrained
        self.freeze_backbone = freeze_backbone
        
        self.backbone = self._build_backbone()
        self.feature_dim = self._get_feature_dim()
        
        if freeze_backbone:
            self._freeze_backbone()
    
    def _build_backbone(self):
        if self.backbone_name == 'resnet50':
            if self.pretrained:
                backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
            else:
                backbone = models.resnet50(weights=None)
            
            if self.input_channels != 3:
                original_conv1 = backbone.conv1
                backbone.conv1 = nn.Conv2d(
                    self.input_channels,
                    original_conv1.out_channels,
                    kernel_size=original_conv1.kernel_size,
                    stride=original_conv1.stride,
                    padding=original_conv1.padding,
                    bias=original_conv1.bias
                )
                
                if self.pretrained and self.input_channels > 3:
                    with torch.no_grad():
                        backbone.conv1.weight[:, :3, :, :] = original_conv1.weight
                        for i in range(3, self.input_channels):
                            backbone.conv1.weight[:, i, :, :] = original_conv1.weight[:, 0, :, :]
            
            modules = list(backbone.children())[:-1]
            backbone = nn.Sequential(*modules)
            
        elif self.backbone_name == 'resnet18':
            if self.pretrained:
                backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            else:
                backbone = models.resnet18(weights=None)
            
            if self.input_channels != 3:
                original_conv1 = backbone.conv1
                backbone.conv1 = nn.Conv2d(
                    self.input_channels,
                    original_conv1.out_channels,
                    kernel_size=original_conv1.kernel_size,
                    stride=original_conv1.stride,
                    padding=original_conv1.padding,
                    bias=original_conv1.bias
                )
            
            modules = list(backbone.children())[:-1]
            backbone = nn.Sequential(*modules)
        
        else:
            raise ValueError(f"Unsupported backbone: {self.backbone_name}")
        
        return backbone
    
    def _get_feature_dim(self):
        if self.backbone_name in ['resnet50', 'resnet101', 'resnet152']:
            return 2048
        elif self.backbone_name in ['resnet18', 'resnet34']:
            return 512
        else:
            raise ValueError(f"Unsupported backbone: {self.backbone_name}")
    
    def _freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = True
    
    def forward(self, x):
        features = self.backbone(x)
        features = features.view(features.size(0), -1)
        return features


class AttentionFusion(nn.Module):
    def __init__(self, feature_dim, num_views, hidden_dim=512):
        super(AttentionFusion, self).__init__()
        
        self.feature_dim = feature_dim
        self.num_views = num_views
        self.hidden_dim = hidden_dim
        
        self.view_attention = nn.Sequential(
            nn.Linear(feature_dim * num_views, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_views),
            nn.Softmax(dim=1)
        )
        
        self.feature_transform = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5)
        )
        
        self.fusion_layer = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, hidden_dim)
        )
    
    def forward(self, view_features):
        batch_size = list(view_features.values())[0].size(0)
        views = list(view_features.keys())
        
        stacked_features = torch.stack([view_features[view] for view in views], dim=1)
        
        concatenated = torch.cat([view_features[view] for view in views], dim=1)
        attention_weights = self.view_attention(concatenated)
        attention_weights = attention_weights.unsqueeze(-1)
        
        weighted_features = stacked_features * attention_weights
        fused_features = torch.sum(weighted_features, dim=1)
        
        transformed_features = self.fusion_layer(fused_features)
        
        return transformed_features, attention_weights.squeeze(-1)


class DepthAwareModule(nn.Module):
    def __init__(self, feature_dim, hidden_dim=256):
        super(DepthAwareModule, self).__init__()
        
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        
        self.hollow_classifier = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        
        self.volume_regressor = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1)
        )
        
        self.feature_gate = nn.Sequential(
            nn.Linear(feature_dim + 2, feature_dim),
            nn.Sigmoid()
        )
    
    def forward(self, features, depth_info=None):
        hollow_prob = self.hollow_classifier(features)
        volume_pred = self.volume_regressor(features)
        
        depth_aware_features = features
        if depth_info is not None:
            batch_size = features.size(0)
            
            is_hollow = torch.tensor([d['is_hollow'] for d in depth_info], 
                                     dtype=torch.float32, device=features.device).unsqueeze(1)
            hollow_score = torch.tensor([d['hollow_score'] for d in depth_info], 
                                        dtype=torch.float32, device=features.device).unsqueeze(1)
            estimated_volume = torch.tensor([d['estimated_volume'] for d in depth_info], 
                                            dtype=torch.float32, device=features.device).unsqueeze(1)
            
            depth_context = torch.cat([hollow_score, estimated_volume], dim=1)
            gate = self.feature_gate(torch.cat([features, depth_context], dim=1))
            depth_aware_features = features * gate
        
        return depth_aware_features, hollow_prob, volume_pred


class MultiViewRGBDClassifier(nn.Module):
    def __init__(self, num_classes=4, views=None, use_depth=True, 
                 backbone_name='resnet50', pretrained=True, freeze_backbone=True):
        super(MultiViewRGBDClassifier, self).__init__()
        
        self.num_classes = num_classes
        self.views = views or train_config.MULTI_VIEW_CONFIG['views']
        self.use_depth = use_depth and train_config.DEPTH_CONFIG['enabled']
        self.backbone_name = backbone_name
        self.pretrained = pretrained
        self.freeze_backbone = freeze_backbone
        
        self.input_channels = 4 if self.use_depth else 3
        
        self.view_encoders = nn.ModuleDict()
        for view in self.views:
            self.view_encoders[view] = ViewEncoder(
                input_channels=self.input_channels,
                backbone_name=backbone_name,
                pretrained=pretrained,
                freeze_backbone=freeze_backbone
            )
        
        self.feature_dim = self.view_encoders[self.views[0]].feature_dim
        self.hidden_dim = 512
        
        self.attention_fusion = AttentionFusion(
            feature_dim=self.feature_dim,
            num_views=len(self.views),
            hidden_dim=self.hidden_dim
        )
        
        self.depth_aware_module = DepthAwareModule(
            feature_dim=self.hidden_dim,
            hidden_dim=256
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(self.hidden_dim, num_classes)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def unfreeze_encoders(self):
        for view in self.views:
            self.view_encoders[view].unfreeze_backbone()
    
    def forward(self, views, depth_info=None):
        view_features = {}
        for view in self.views:
            if view in views:
                view_features[view] = self.view_encoders[view](views[view])
        
        fused_features, attention_weights = self.attention_fusion(view_features)
        
        depth_aware_features, hollow_prob, volume_pred = self.depth_aware_module(
            fused_features, depth_info
        )
        
        logits = self.classifier(depth_aware_features)
        
        return {
            'logits': logits,
            'fused_features': fused_features,
            'depth_aware_features': depth_aware_features,
            'attention_weights': attention_weights,
            'hollow_prob': hollow_prob,
            'volume_pred': volume_pred,
            'view_features': view_features
        }


class MultiViewLoss(nn.Module):
    def __init__(self, num_classes=4, lambda_class=1.0, lambda_hollow=0.1, lambda_volume=0.05):
        super(MultiViewLoss, self).__init__()
        
        self.lambda_class = lambda_class
        self.lambda_hollow = lambda_hollow
        self.lambda_volume = lambda_volume
        
        self.class_loss = nn.CrossEntropyLoss()
        self.hollow_loss = nn.BCELoss()
        self.volume_loss = nn.MSELoss()
    
    def forward(self, outputs, targets, depth_info=None):
        class_loss = self.class_loss(outputs['logits'], targets)
        
        total_loss = self.lambda_class * class_loss
        
        if depth_info is not None and 'hollow_prob' in outputs:
            try:
                hollow_targets = torch.tensor([d['is_hollow'] for d in depth_info], 
                                              dtype=torch.float32, 
                                              device=outputs['hollow_prob'].device).unsqueeze(1)
                hollow_loss = self.hollow_loss(outputs['hollow_prob'], hollow_targets)
                total_loss = total_loss + self.lambda_hollow * hollow_loss
            except:
                pass
        
        return {
            'total_loss': total_loss,
            'class_loss': class_loss,
            'hollow_loss': hollow_loss if 'hollow_loss' in locals() else None,
            'volume_loss': None
        }


def create_multi_view_model(num_classes=4, use_depth=True, backbone_name='resnet50', 
                            pretrained=True, freeze_backbone=True):
    print(f"\nCreating Multi-View RGB-D Model:")
    print(f"  Backbone: {backbone_name}")
    print(f"  Number of classes: {num_classes}")
    print(f"  Use depth: {use_depth}")
    print(f"  Views: {train_config.MULTI_VIEW_CONFIG['views']}")
    print(f"  Freeze backbone: {freeze_backbone}")
    
    model = MultiViewRGBDClassifier(
        num_classes=num_classes,
        use_depth=use_depth,
        backbone_name=backbone_name,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone
    )
    
    print(f"\nModel architecture summary:")
    print(f"  Input channels per view: {model.input_channels}")
    print(f"  Feature dimension: {model.feature_dim}")
    print(f"  Hidden dimension: {model.hidden_dim}")
    print(f"  Number of view encoders: {len(model.view_encoders)}")
    
    return model


def load_multi_view_model(model_path, num_classes=4, use_depth=True, device='cpu'):
    print(f"Loading Multi-View RGB-D model from: {model_path}")
    
    model = create_multi_view_model(
        num_classes=num_classes,
        use_depth=use_depth,
        pretrained=False,
        freeze_backbone=False
    )
    
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
    
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device)
    model.eval()
    
    print("Model loaded successfully!")
    
    return model
