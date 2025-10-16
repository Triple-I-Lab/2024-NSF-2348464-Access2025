import numpy as np
import json
import os
from typing import Tuple, Callable


class PolynomialApproximation:
    """Generate polynomial approximation coefficients for activation functions"""
    
    def __init__(self, save_dir: str = "coefficients"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
    
    def compute_coefficients(self, 
                            target_func: Callable,
                            func_name: str,
                            degree: int,
                            interval: Tuple[float, float],
                            num_points: int = 10000) -> dict:
        """
        Algorithm 2: Polynomial Approximation Function Coefficients
        Uses numpy polyfit for stable polynomial fitting
        
        Args:
            target_func: Original function (e.g., ReLU or Sigmoid)
            func_name: Name for saving ('relu' or 'sigmoid')
            degree: Polynomial degree (3, 5, 7, 9, etc.)
            interval: Approximation interval (a, b)
            num_points: Number of sampling points
            
        Returns:
            Dictionary with coefficients and PSE
        """
        a, b = interval
        
        # Step 1: Generate x values
        x_values = np.linspace(a, b, num_points)
        y_values = target_func(x_values)
        
        # Step 2: Fit polynomial using numpy polyfit
        # Returns coefficients in descending order: [p0, p1, ..., pn]
        coefficients = np.polyfit(x_values, y_values, degree)
        
        # Step 3: Create polynomial object for easy evaluation
        poly = np.poly1d(coefficients)
        
        # Step 4: Compute predictions
        y_pred = poly(x_values)
        
        
        # Step 5: Compute absolute squared error 
        squared_diff = (y_values - y_pred) ** 2
        squared_error = np.sum(squared_diff)
        
        result = {
            'function': func_name,
            'degree': degree,
            'interval': list(interval),
            'coefficients': coefficients.tolist(),
            'squared_error': float(squared_error),
            'num_points': num_points
        }
        
        # Save to file
        filename = f"{func_name}_deg{degree}_interval{int(a)}to{int(b)}.json"
        filepath = os.path.join(self.save_dir, filename)
        with open(filepath, 'w') as f:
            json.dump(result, f, indent=2)
        
        print(f"[{func_name.upper()}] Degree {degree}, Interval [{a}, {b}]")
        print(f"  Squared Error: {squared_error:.6f}")
        print(f"  Saved to: {filepath}")
        print()
        
        return result
    
    def _compute_pse(self, y_true, y_pred):
        """
        Compute Percent Squared Error
        PSE = (1/N) * sum((y_pred - y_true)^2 / y_true^2) * 100
        """
        # Avoid division by zero - only compute where y_true is significant
        mask = np.abs(y_true) > 1e-8
        if not np.any(mask):
            # If all values near zero, return MSE-based metric
            return float(np.mean((y_pred - y_true) ** 2) * 100)
        
        pse = np.mean(((y_pred[mask] - y_true[mask]) / y_true[mask]) ** 2) * 100
        return pse
    
    def generate_all_paper_coefficients(self):
        """Generate all coefficients from Table 3 in the paper"""
        
        # Define activation functions
        sigmoid = lambda x: 1 / (1 + np.exp(-np.clip(x, -500, 500)))
        relu = lambda x: np.maximum(0, x)
        
        results = {}
        
        print("=" * 70)
        print("Generating Polynomial Approximation Coefficients (Table 3)")
        print("=" * 70)
        print()
        
        # ReLU: degrees 5, 7, 9 on interval [-5, 5]
        print("A-ReLU on interval [-5, 5]:")
        print("-" * 70)
        for deg in [5, 7, 9]:
            key = f"relu_deg{deg}_-5to5"
            results[key] = self.compute_coefficients(
                relu, 'relu', deg, (-5, 5)
            )
        
        # Sigmoid: degrees 5, 7, 9 on interval [-5, 5]
        print("A-Sigmoid on interval [-5, 5]:")
        print("-" * 70)
        for deg in [5, 7, 9]:
            key = f"sigmoid_deg{deg}_-5to5"
            results[key] = self.compute_coefficients(
                sigmoid, 'sigmoid', deg, (-5, 5)
            )
        
        # ReLU: degrees 5, 7, 9 on interval [-10, 10]
        print("A-ReLU on interval [-10, 10]:")
        print("-" * 70)
        for deg in [5, 7, 9]:
            key = f"relu_deg{deg}_-10to10"
            results[key] = self.compute_coefficients(
                relu, 'relu', deg, (-10, 10)
            )
        
        # Sigmoid: degrees 5, 7, 9 on interval [-10, 10]
        print("A-Sigmoid on interval [-10, 10]:")
        print("-" * 70)
        for deg in [5, 7, 9]:
            key = f"sigmoid_deg{deg}_-10to10"
            results[key] = self.compute_coefficients(
                sigmoid, 'sigmoid', deg, (-10, 10)
            )
        
        # Save summary
        summary_path = os.path.join(self.save_dir, "summary.json")
        with open(summary_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print("=" * 70)
        print(f"All coefficients saved to: {self.save_dir}/")
        print(f"Summary saved to: {summary_path}")
        print("=" * 70)
        
        return results


class ActivationFunction:
    """Load and use pre-computed polynomial activation functions"""
    
    def __init__(self, coeff_dir: str = "coefficients"):
        self.coeff_dir = coeff_dir
        self.poly = None
    
    def load(self, func_name: str, degree: int, interval: Tuple[int, int]):
        """Load pre-computed coefficients"""
        a, b = interval
        filename = f"{func_name}_deg{degree}_interval{int(a)}to{int(b)}.json"
        filepath = os.path.join(self.coeff_dir, filename)
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(
                f"Coefficients not found: {filepath}\n"
                f"Run generate_all_paper_coefficients() first."
            )
        
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        self.coefficients = np.array(data['coefficients'])
        self.degree = data['degree']
        self.interval = tuple(data['interval'])
        self.func_name = data['function']
        self.squared_error = data.get('squared_error', None)
        
        # Create polynomial object for efficient evaluation
        self.poly = np.poly1d(self.coefficients)
        
        return self
    
    def __call__(self, x):
        """Evaluate polynomial activation"""
        if self.poly is None:
            raise ValueError("Coefficients not loaded. Call load() first.")
        return self.poly(x)
    
    def info(self):
        """Print activation function info"""
        print(f"Function: {self.func_name.upper()}")
        print(f"Degree: {self.degree}")
        print(f"Interval: {self.interval}")
        if self.squared_error is not None:
            print(f"Squared Error: {self.squared_error:.6f}")
        print(f"Coefficients: {self.coefficients.tolist()}")


# Convenience classes
class AReLU(ActivationFunction):
    """A-ReLU activation function"""
    
    def __init__(self, degree: int = 9, interval: Tuple[int, int] = (-5, 5)):
        super().__init__()
        self.load('relu', degree, interval)


class ASigmoid(ActivationFunction):
    """A-Sigmoid activation function"""
    
    def __init__(self, degree: int = 5, interval: Tuple[int, int] = (-5, 5)):
        super().__init__()
        self.load('sigmoid', degree, interval)


class XSquared:
    """X-squared activation (baseline from CryptoNets)"""
    
    def __init__(self):
        self.degree = 2
    
    def __call__(self, x):
        return np.array(x) ** 2


# Test and verification
if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("STEP 1: Generate all polynomial approximation coefficients")
    print("=" * 70)
    
    poly_approx = PolynomialApproximation(save_dir="coefficients")
    results = poly_approx.generate_all_paper_coefficients()
    
    print("\n" + "=" * 70)
    print("STEP 2: Test loading and using activation functions")
    print("=" * 70)
    
    # Test A-ReLU degree 9
    print("\nTest 1: A-ReLU (degree 9, interval [-5, 5])")
    print("-" * 70)
    arelu = AReLU(degree=9, interval=(-5, 5))
    arelu.info()
    
    test_x = np.array([-5, -2, -0.5, 0, 0.5, 2, 5])
    relu_true = np.maximum(0, test_x)
    relu_approx = arelu(test_x)
    
    print(f"\nInput:      {test_x}")
    print(f"True ReLU:  {relu_true}")
    print(f"Approx:     {relu_approx}")
    print(f"Error:      {np.abs(relu_approx - relu_true)}")
    print(f"Max Error:  {np.max(np.abs(relu_approx - relu_true)):.6f}")
    
    # Test A-Sigmoid degree 5
    print("\n" + "-" * 70)
    print("Test 2: A-Sigmoid (degree 5, interval [-5, 5])")
    print("-" * 70)
    asigmoid = ASigmoid(degree=5, interval=(-5, 5))
    asigmoid.info()
    
    test_x = np.array([-5, -2, -0.5, 0, 0.5, 2, 5])
    sigmoid_true = 1 / (1 + np.exp(-test_x))
    sigmoid_approx = asigmoid(test_x)
    
    print(f"\nInput:         {test_x}")
    print(f"True Sigmoid:  {sigmoid_true}")
    print(f"Approx:        {sigmoid_approx}")
    print(f"Error:         {np.abs(sigmoid_approx - sigmoid_true)}")
    print(f"Max Error:     {np.max(np.abs(sigmoid_approx - sigmoid_true)):.6f}")
    
    # Test X-squared
    print("\n" + "-" * 70)
    print("Test 3: X-squared (baseline)")
    print("-" * 70)
    xsq = XSquared()
    test_x = np.array([-2, -1, 0, 1, 2])
    print(f"Input:  {test_x}")
    print(f"Output: {xsq(test_x)}")
    
    # Test comparison across all degrees
    print("\n" + "=" * 70)
    print("STEP 3: Compare approximation quality across degrees")
    print("=" * 70)
    
    print("\nReLU approximation quality:")
    test_range = np.linspace(-5, 5, 1000)
    relu_true = np.maximum(0, test_range)
    
    for deg in [5, 7, 9]:
        arelu_test = AReLU(degree=deg, interval=(-5, 5))
        relu_approx = arelu_test(test_range)
        max_error = np.max(np.abs(relu_approx - relu_true))
        mean_error = np.mean(np.abs(relu_approx - relu_true))
        print(f"  Degree {deg}: Max Error = {max_error:.6f}, Mean Error = {mean_error:.6f}")
    
    print("\nSigmoid approximation quality:")
    sigmoid_true = 1 / (1 + np.exp(-test_range))
    
    for deg in [5, 7, 9]:
        asigmoid_test = ASigmoid(degree=deg, interval=(-5, 5))
        sigmoid_approx = asigmoid_test(test_range)
        max_error = np.max(np.abs(sigmoid_approx - sigmoid_true))
        mean_error = np.mean(np.abs(sigmoid_approx - sigmoid_true))
        print(f"  Degree {deg}: Max Error = {max_error:.6f}, Mean Error = {mean_error:.6f}")
    
    print("\n" + "=" * 70)
    print("All tests completed!")
    print(f"Coefficients saved in: {poly_approx.save_dir}/")
    print("=" * 70)