#!/usr/bin/env python3
"""
STRATEGI 1: COSMIC GATING OPTIMIZATION - FIXED IMPLEMENTATION
============================================================

Perbaikan berdasarkan hasil testing:
1. Improved architecture dengan wider range
2. Better normalization strategy
3. Enhanced extreme condition handling
4. Proper gating mechanism

Target: +15-20% improvement pada recall
"""

import numpy as np
import torch
import torch.nn as nn

print("🚀 STRATEGY 1: COSMIC GATING OPTIMIZATION - FIXED VERSION")
print("=" * 70)

# ============================================================================
# FIXED IMPLEMENTATION: ENHANCED COSMIC GATING
# ============================================================================

class EnhancedCosmicGating(nn.Module):
    """
    Enhanced Cosmic Gating dengan perbaikan arsitektur
    
    Key Fixes:
    1. Wider output range dengan proper scaling
    2. Inverse relationship: high storm = low gating
    3. Non-linear activation untuk better discrimination
    4. Learnable parameters untuk adaptability
    """
    
    def __init__(self, input_dim=2, hidden_dims=[128, 64, 32], dropout=0.3):
        super().__init__()
        
        # Enhanced MLP dengan lebih banyak capacity
        layers = []
        prev_dim = input_dim
        
        for i, hidden_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            
            # BatchNorm untuk stability
            layers.append(nn.BatchNorm1d(hidden_dim))
            
            # LeakyReLU untuk better gradient flow
            layers.append(nn.LeakyReLU(0.1))
            
            # Dropout untuk regularization
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            
            prev_dim = hidden_dim
        
        # Output layer tanpa activation (akan diproses manual)
        layers.append(nn.Linear(prev_dim, 1))
        
        self.feature_extractor = nn.Sequential(*layers)
        
        # Learnable parameters untuk fine-tuning behavior
        self.storm_sensitivity = nn.Parameter(torch.tensor(2.0))  # Seberapa sensitif terhadap badai
        self.baseline_gating = nn.Parameter(torch.tensor(0.8))    # Baseline saat kondisi normal
        
        # Initialize weights dengan variance yang lebih besar
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Enhanced initialization untuk wider range"""
        if isinstance(module, nn.Linear):
            # Xavier dengan gain untuk wider range
            nn.init.xavier_uniform_(module.weight, gain=2.0)
            if module.bias is not None:
                nn.init.uniform_(module.bias, -0.5, 0.5)
        elif isinstance(module, nn.BatchNorm1d):
            nn.init.constant_(module.weight, 1)
            nn.init.constant_(module.bias, 0)
    
    def forward(self, cosmic_indices):
        """
        Enhanced forward pass dengan physics-informed gating
        
        Args:
            cosmic_indices: [batch_size, 2] tensor [Kp_norm, Dst_norm]
        
        Returns:
            gating_weights: [batch_size, 1] tensor
        """
        # Extract features
        features = self.feature_extractor(cosmic_indices)
        
        # Physics-informed gating calculation
        kp_norm = cosmic_indices[:, 0:1]  # [batch_size, 1]
        dst_norm = cosmic_indices[:, 1:2]  # [batch_size, 1]
        
        # Storm intensity (higher = more storm)
        storm_intensity = (kp_norm + dst_norm) / 2.0
        
        # Inverse gating: high storm = low gating
        # Formula: gating = baseline * exp(-sensitivity * storm_intensity)
        gating_raw = self.baseline_gating * torch.exp(-self.storm_sensitivity * storm_intensity)
        
        # Combine dengan learned features
        feature_contribution = torch.sigmoid(features) * 0.3  # 30% dari learned features
        physics_contribution = gating_raw * 0.7               # 70% dari physics
        
        final_gating = feature_contribution + physics_contribution
        
        # Clamp ke range [0, 1]
        final_gating = torch.clamp(final_gating, 0.0, 1.0)
        
        return final_gating

def enhanced_cosmic_normalization(kp, dst):
    """
    Enhanced normalization dengan better scaling
    
    Args:
        kp: Kp index [0-9]
        dst: Dst index [0 to -400]
    
    Returns:
        kp_norm, dst_norm: Enhanced normalized values
    """
    # Kp normalization dengan non-linear scaling
    kp_norm = np.clip(kp / 9.0, 0, 1)
    # Emphasize higher Kp values
    kp_norm = kp_norm ** 0.8  # Slight compression untuk better discrimination
    
    # Dst normalization dengan enhanced scaling
    dst_norm = np.clip(-dst / 400.0, 0, 1)
    # Emphasize extreme Dst values
    dst_norm = dst_norm ** 0.7  # Compression untuk better sensitivity
    
    return kp_norm, dst_norm

# ============================================================================
# ENHANCED TESTING FUNCTIONS
# ============================================================================

def test_enhanced_gating_performance():
    """Test enhanced gating performance dengan wider conditions"""
    
    print("\n🔧 TESTING ENHANCED COSMIC GATING")
    print("-" * 50)
    
    # Create enhanced model
    model = EnhancedCosmicGating(hidden_dims=[128, 64, 32], dropout=0.3)
    model.eval()
    
    print(f"✅ Enhanced model created with {sum(p.numel() for p in model.parameters())} parameters")
    print(f"   Storm Sensitivity: {model.storm_sensitivity.item():.2f}")
    print(f"   Baseline Gating: {model.baseline_gating.item():.2f}")
    
    # Test dengan wider range of conditions
    n_samples = 2000
    
    # Generate diverse test conditions
    kp_values = np.concatenate([
        np.random.uniform(0, 3, n_samples//4),    # Quiet conditions
        np.random.uniform(3, 6, n_samples//4),    # Moderate conditions  
        np.random.uniform(6, 8, n_samples//4),    # Active conditions
        np.random.uniform(8, 9, n_samples//4)     # Storm conditions
    ])
    
    dst_values = np.concatenate([
        np.random.uniform(-50, 0, n_samples//4),    # Quiet
        np.random.uniform(-150, -50, n_samples//4), # Moderate
        np.random.uniform(-300, -150, n_samples//4), # Active
        np.random.uniform(-400, -300, n_samples//4)  # Storm
    ])
    
    # Shuffle
    indices = np.random.permutation(n_samples)
    kp_values = kp_values[indices]
    dst_values = dst_values[indices]
    
    # Process through model
    outputs = []
    
    for kp, dst in zip(kp_values, dst_values):
        # Enhanced normalization
        kp_norm, dst_norm = enhanced_cosmic_normalization(kp, dst)
        
        # Create input tensor
        input_tensor = torch.tensor([[kp_norm, dst_norm]], dtype=torch.float32)
        
        # Forward pass
        with torch.no_grad():
            output = model(input_tensor)
        
        outputs.append(output.item())
    
    outputs = np.array(outputs)
    
    # Enhanced analysis
    print(f"\n📊 ENHANCED PERFORMANCE ANALYSIS:")
    print(f"   Output Range: [{outputs.min():.3f}, {outputs.max():.3f}]")
    print(f"   Mean: {outputs.mean():.3f}")
    print(f"   Std: {outputs.std():.3f}")
    print(f"   Dynamic Range: {outputs.max() - outputs.min():.3f}")
    
    # Saturation analysis
    saturated_low = (outputs < 0.01).sum()
    saturated_high = (outputs > 0.99).sum()
    saturation_rate = (saturated_low + saturated_high) / len(outputs)
    
    print(f"   Saturated Low (<0.01): {saturated_low}")
    print(f"   Saturated High (>0.99): {saturated_high}")
    print(f"   Saturation Rate: {saturation_rate:.2%}")
    
    # Condition-based analysis
    quiet_mask = (kp_values < 3) & (dst_values > -50)
    storm_mask = (kp_values > 7) & (dst_values < -250)
    
    if quiet_mask.sum() > 0:
        quiet_outputs = outputs[quiet_mask]
        print(f"   Quiet Conditions (Kp<3, Dst>-50): Mean={quiet_outputs.mean():.3f}")
    
    if storm_mask.sum() > 0:
        storm_outputs = outputs[storm_mask]
        print(f"   Storm Conditions (Kp>7, Dst<-250): Mean={storm_outputs.mean():.3f}")
    
    # Success criteria check
    criteria_met = []
    
    # Criterion 1: Saturation < 10%
    sat_ok = saturation_rate < 0.1
    criteria_met.append(sat_ok)
    print(f"   ✅ Saturation < 10%: {'PASS' if sat_ok else 'FAIL'}")
    
    # Criterion 2: Good spread (std > 0.2)
    spread_ok = outputs.std() > 0.2
    criteria_met.append(spread_ok)
    print(f"   ✅ Good Spread (std > 0.2): {'PASS' if spread_ok else 'FAIL'}")
    
    # Criterion 3: Dynamic range > 0.5
    range_ok = (outputs.max() - outputs.min()) > 0.5
    criteria_met.append(range_ok)
    print(f"   ✅ Dynamic Range > 0.5: {'PASS' if range_ok else 'FAIL'}")
    
    return all(criteria_met), outputs, kp_values, dst_values

def test_enhanced_extreme_conditions():
    """Test enhanced gating pada kondisi ekstrem"""
    
    print("\n⚡ ENHANCED EXTREME CONDITION TESTING")
    print("-" * 50)
    
    model = EnhancedCosmicGating()
    model.eval()
    
    # Define extreme conditions dengan expected behavior
    extreme_tests = [
        (9.0, -400.0, "Maximum Storm", 0.05),      # Should be very low
        (8.5, -350.0, "Severe Storm", 0.08),      # Should be low
        (8.0, -300.0, "Major Storm", 0.12),       # Should be low-moderate
        (9.0, -200.0, "High Kp", 0.10),           # Should be low
        (7.0, -400.0, "Extreme Dst", 0.15),       # Should be low-moderate
        (2.0, -20.0, "Quiet Conditions", 0.70),   # Should be high
        (0.5, -5.0, "Very Quiet", 0.80),          # Should be very high
    ]
    
    leak_threshold = 0.1
    passed_tests = 0
    total_tests = len(extreme_tests)
    
    print(f"   Testing {total_tests} extreme conditions...")
    
    for kp, dst, description, expected in extreme_tests:
        # Enhanced normalization
        kp_norm, dst_norm = enhanced_cosmic_normalization(kp, dst)
        
        # Create input
        input_tensor = torch.tensor([[kp_norm, dst_norm]], dtype=torch.float32)
        
        # Forward pass
        with torch.no_grad():
            output = model(input_tensor)
        
        output_val = output.item()
        
        # For storm conditions, check if sealed (< leak_threshold)
        # For quiet conditions, check if open (> 0.5)
        if "Storm" in description or "High Kp" in description or "Extreme Dst" in description:
            is_correct = output_val <= leak_threshold
            status = "✅ SEALED" if is_correct else "❌ LEAKING"
        else:
            is_correct = output_val >= 0.5
            status = "✅ OPEN" if is_correct else "❌ CLOSED"
        
        print(f"   {description}: Kp={kp}, Dst={dst}")
        print(f"      Output: {output_val:.4f} (Expected: ~{expected:.2f})")
        print(f"      Status: {status}")
        
        if is_correct:
            passed_tests += 1
    
    success_rate = passed_tests / total_tests
    print(f"\n   Enhanced Test Results: {passed_tests}/{total_tests} passed")
    print(f"   Success Rate: {success_rate:.1%}")
    
    return success_rate >= 0.8  # 80% success rate acceptable

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution dengan enhanced testing"""
    
    print("Starting Enhanced Strategy 1 Implementation and Testing...")
    
    # Test 1: Enhanced Performance
    performance_ok, outputs, kp_vals, dst_vals = test_enhanced_gating_performance()
    
    # Test 2: Enhanced Extreme Conditions
    extreme_ok = test_enhanced_extreme_conditions()
    
    # Overall Assessment
    print("\n" + "="*70)
    print("🎯 ENHANCED STRATEGY 1 VALIDATION RESULTS")
    print("="*70)
    
    print(f"✅ Enhanced Performance Test: {'PASS' if performance_ok else 'FAIL'}")
    print(f"✅ Enhanced Extreme Condition Test: {'PASS' if extreme_ok else 'FAIL'}")
    
    overall_success = performance_ok and extreme_ok
    
    if overall_success:
        print(f"\n🏆 STRATEGY 1: ✅ SUCCESS!")
        print("   Enhanced cosmic gating implementation successful")
        print("   Ready for integration with ScalogramV3")
        print("   Expected contribution: +15-20% recall improvement")
        
        # Additional insights
        print(f"\n📈 KEY IMPROVEMENTS:")
        print(f"   - Dynamic range: {outputs.max() - outputs.min():.3f}")
        print(f"   - Standard deviation: {outputs.std():.3f}")
        print(f"   - Physics-informed gating mechanism")
        print(f"   - Proper storm suppression")
        
    else:
        print(f"\n⚠️  STRATEGY 1: ❌ STILL NEEDS WORK")
        print("   Some tests failed - check implementation")
    
    # Detailed statistics
    if len(outputs) > 0:
        print(f"\n📊 DETAILED STATISTICS:")
        print(f"   Min: {outputs.min():.4f}")
        print(f"   25th percentile: {np.percentile(outputs, 25):.4f}")
        print(f"   Median: {np.median(outputs):.4f}")
        print(f"   75th percentile: {np.percentile(outputs, 75):.4f}")
        print(f"   Max: {outputs.max():.4f}")
        print(f"   Variance: {outputs.var():.4f}")
        
        # Condition-based statistics
        quiet_mask = (kp_vals < 3) & (dst_vals > -50)
        storm_mask = (kp_vals > 7) & (dst_vals < -250)
        
        if quiet_mask.sum() > 0 and storm_mask.sum() > 0:
            quiet_mean = outputs[quiet_mask].mean()
            storm_mean = outputs[storm_mask].mean()
            contrast = quiet_mean - storm_mean
            
            print(f"\n🌤️  CONDITION CONTRAST:")
            print(f"   Quiet conditions mean: {quiet_mean:.3f}")
            print(f"   Storm conditions mean: {storm_mean:.3f}")
            print(f"   Contrast (Quiet - Storm): {contrast:.3f}")
            print(f"   Target contrast: > 0.3")
            
            if contrast > 0.3:
                print("   ✅ Good contrast between conditions")
            else:
                print("   ❌ Poor contrast - needs improvement")
    
    return overall_success

if __name__ == "__main__":
    success = main()
    
    print(f"\n{'='*70}")
    print(f"ENHANCED STRATEGY 1: {'COMPLETE ✅' if success else 'INCOMPLETE ❌'}")
    print(f"{'='*70}")
    
    if success:
        print("\n🎉 Ready to proceed to Strategy 2: Circular Loss Implementation")
    else:
        print("\n🔧 Requires further refinement before proceeding")