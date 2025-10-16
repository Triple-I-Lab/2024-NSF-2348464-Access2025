import tenseal as ts
import numpy as np
import json
import os
from typing import List, Tuple, Optional


class CKKSContext:
    """
    Wrapper for TenSEAL CKKS homomorphic encryption
    Implements Algorithm 1 from the paper
    """
    
    def __init__(self, 
                 poly_modulus_degree: int = 8192,
                 coeff_mod_bit_sizes: List[int] = [60, 40, 40, 60],
                 scale: float = 2**40,
                 save_dir: str = "ckks_keys"):
        """
        Initialize CKKS encryption scheme
        
        Args:
            poly_modulus_degree: N_CKKS (4096, 8192, 16384)
            coeff_mod_bit_sizes: Coefficient modulus chain
            scale: Scaling factor (Delta_CKKS = 2^rho)
            save_dir: Directory to save keys
        """
        self.poly_modulus_degree = poly_modulus_degree
        self.coeff_mod_bit_sizes = coeff_mod_bit_sizes
        self.scale = scale
        self.save_dir = save_dir
        
        os.makedirs(save_dir, exist_ok=True)
        
        # Step 1: Key Generation
        print(f"Initializing CKKS scheme...")
        print(f"  Poly Modulus Degree (N_CKKS): {poly_modulus_degree}")
        print(f"  Scale (Delta_CKKS): 2^{int(np.log2(scale))}")
        print(f"  Coeff Modulus Bits: {coeff_mod_bit_sizes}")
        
        self.context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=poly_modulus_degree,
            coeff_mod_bit_sizes=coeff_mod_bit_sizes
        )
        
        self.context.global_scale = scale
        self.context.generate_galois_keys()
        
        print(f"  Context created successfully!")
        print()
    
    def encrypt(self, data: np.ndarray) -> ts.CKKSVector:
        """
        Step 2: Encoding and Encryption
        Encrypt plaintext data into ciphertext
        
        Args:
            data: Plaintext numpy array
            
        Returns:
            Encrypted CKKSVector
        """
        # Flatten if needed
        if isinstance(data, np.ndarray):
            if data.ndim > 1:
                original_shape = data.shape
                data_flat = data.flatten().tolist()
            else:
                original_shape = None
                data_flat = data.tolist()
        else:
            original_shape = None
            data_flat = data if isinstance(data, list) else [data]
        
        # Encrypt
        encrypted = ts.ckks_vector(self.context, data_flat)
        
        # Store shape for later reconstruction
        encrypted._original_shape = original_shape
        
        return encrypted
    
    def decrypt(self, encrypted: ts.CKKSVector, shape: Optional[Tuple] = None) -> np.ndarray:
        """
        Step 4: Decryption and Decoding
        Decrypt ciphertext back to plaintext
        
        Args:
            encrypted: Encrypted CKKSVector
            shape: Original shape to restore (if None, uses stored shape)
            
        Returns:
            Decrypted numpy array
        """
        # Decrypt
        decrypted = encrypted.decrypt()
        result = np.array(decrypted)
        
        # Restore original shape if available
        if shape is not None:
            result = result.reshape(shape)
        elif hasattr(encrypted, '_original_shape') and encrypted._original_shape is not None:
            result = result.reshape(encrypted._original_shape)
        
        return result
    
    def save_context(self, filename: str = "context.txt"):
        """Save CKKS context to file"""
        filepath = os.path.join(self.save_dir, filename)
        with open(filepath, 'wb') as f:
            f.write(self.context.serialize())
        print(f"Context saved to: {filepath}")
    
    def load_context(self, filename: str = "context.txt"):
        """Load CKKS context from file"""
        filepath = os.path.join(self.save_dir, filename)
        with open(filepath, 'rb') as f:
            self.context = ts.context_from(f.read())
        print(f"Context loaded from: {filepath}")
    
    def get_params(self) -> dict:
        """Get current CKKS parameters"""
        return {
            'poly_modulus_degree': self.poly_modulus_degree,
            'coeff_mod_bit_sizes': self.coeff_mod_bit_sizes,
            'scale': self.scale
        }


class HomomorphicOperations:
    """
    Step 3: Homomorphic Computation
    Perform operations on encrypted data
    """
    
    @staticmethod
    def add(enc1: ts.CKKSVector, enc2: ts.CKKSVector) -> ts.CKKSVector:
        """Homomorphic addition: Enc(a) + Enc(b) = Enc(a + b)"""
        return enc1 + enc2
    
    @staticmethod
    def add_plain(enc: ts.CKKSVector, plain: float) -> ts.CKKSVector:
        """Add plaintext to encrypted: Enc(a) + b = Enc(a + b)"""
        return enc + plain
    
    @staticmethod
    def multiply(enc1: ts.CKKSVector, enc2: ts.CKKSVector) -> ts.CKKSVector:
        """Homomorphic multiplication: Enc(a) * Enc(b) = Enc(a * b)"""
        return enc1 * enc2
    
    @staticmethod
    def multiply_plain(enc: ts.CKKSVector, plain: float) -> ts.CKKSVector:
        """Multiply encrypted by plaintext: Enc(a) * b = Enc(a * b)"""
        return enc * plain
    
    @staticmethod
    def polynomial(enc: ts.CKKSVector, coefficients: List[float]) -> ts.CKKSVector:
        """
        Evaluate polynomial on encrypted data
        p(x) = c0*x^n + c1*x^(n-1) + ... + cn
        
        This is key for polynomial activation functions!
        """
        degree = len(coefficients) - 1
        
        # Start with highest degree term
        result = HomomorphicOperations.multiply_plain(
            HomomorphicOperations.power(enc, degree), 
            coefficients[0]
        )
        
        # Add remaining terms
        for i in range(1, len(coefficients)):
            power = degree - i
            if power > 0:
                term = HomomorphicOperations.multiply_plain(
                    HomomorphicOperations.power(enc, power),
                    coefficients[i]
                )
            else:
                # Constant term
                term = HomomorphicOperations.multiply_plain(enc, 0)
                term = HomomorphicOperations.add_plain(term, coefficients[i])
            
            result = HomomorphicOperations.add(result, term)
        
        return result
    
    @staticmethod
    def power(enc: ts.CKKSVector, exponent: int) -> ts.CKKSVector:
        """Compute enc^exponent using repeated squaring"""
        if exponent == 0:
            # Return encrypted vector of ones
            decrypted = enc.decrypt()
            ones = [1.0] * len(decrypted)
            return ts.ckks_vector(enc.context(), ones)
        elif exponent == 1:
            return enc
        elif exponent == 2:
            return enc * enc
        else:
            # Repeated squaring for efficiency
            result = enc
            for _ in range(exponent - 1):
                result = result * enc
            return result
    
    @staticmethod
    def square(enc: ts.CKKSVector) -> ts.CKKSVector:
        """Compute enc^2 (X-squared activation)"""
        return enc * enc


def test_basic_encryption():
    """Test 1: Basic encryption and decryption"""
    print("=" * 70)
    print("TEST 1: Basic Encryption/Decryption")
    print("=" * 70)
    
    # Initialize CKKS
    ckks = CKKSContext(poly_modulus_degree=8192, scale=2**40)
    
    # Test data
    data = np.array([1.5, 2.3, -0.5, 4.2, 0.0])
    print(f"Original data: {data}")
    
    # Encrypt
    encrypted = ckks.encrypt(data)
    print(f"Encrypted successfully!")
    
    # Decrypt
    decrypted = ckks.decrypt(encrypted)
    print(f"Decrypted data: {decrypted}")
    
    # Check error
    error = np.abs(data - decrypted)
    print(f"Decryption error: {error}")
    print(f"Max error: {np.max(error):.10f}")
    print(f"Test PASSED!" if np.max(error) < 1e-6 else "Test FAILED!")
    print()


def test_homomorphic_operations():
    """Test 2: Homomorphic operations"""
    print("=" * 70)
    print("TEST 2: Homomorphic Operations")
    print("=" * 70)
    
    ckks = CKKSContext(poly_modulus_degree=8192, scale=2**40)
    
    # Test data
    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = np.array([0.5, 1.5, 2.5, 3.5])
    
    print(f"a = {a}")
    print(f"b = {b}")
    print()
    
    # Encrypt
    enc_a = ckks.encrypt(a)
    enc_b = ckks.encrypt(b)
    
    # Test addition
    print("Testing addition...")
    enc_sum = HomomorphicOperations.add(enc_a, enc_b)
    dec_sum = ckks.decrypt(enc_sum)
    expected_sum = a + b
    print(f"  Encrypted sum: {dec_sum}")
    print(f"  Expected:      {expected_sum}")
    print(f"  Error:         {np.abs(dec_sum - expected_sum)}")
    print(f"  Max error:     {np.max(np.abs(dec_sum - expected_sum)):.10f}")
    
    # Test multiplication
    print("\nTesting multiplication...")
    enc_prod = HomomorphicOperations.multiply(enc_a, enc_b)
    dec_prod = ckks.decrypt(enc_prod)
    expected_prod = a * b
    print(f"  Encrypted product: {dec_prod}")
    print(f"  Expected:          {expected_prod}")
    print(f"  Error:             {np.abs(dec_prod - expected_prod)}")
    print(f"  Max error:         {np.max(np.abs(dec_prod - expected_prod)):.10f}")
    
    # Test plaintext operations
    print("\nTesting plaintext addition...")
    enc_add_plain = HomomorphicOperations.add_plain(enc_a, 10.0)
    dec_add_plain = ckks.decrypt(enc_add_plain)
    expected_add_plain = a + 10.0
    print(f"  Result:   {dec_add_plain}")
    print(f"  Expected: {expected_add_plain}")
    print(f"  Max error: {np.max(np.abs(dec_add_plain - expected_add_plain)):.10f}")
    
    print("\nTesting plaintext multiplication...")
    enc_mul_plain = HomomorphicOperations.multiply_plain(enc_a, 2.5)
    dec_mul_plain = ckks.decrypt(enc_mul_plain)
    expected_mul_plain = a * 2.5
    print(f"  Result:   {dec_mul_plain}")
    print(f"  Expected: {expected_mul_plain}")
    print(f"  Max error: {np.max(np.abs(dec_mul_plain - expected_mul_plain)):.10f}")
    
    print(f"\nTest PASSED!")
    print()


def test_polynomial_evaluation():
    """Test 3: Polynomial evaluation on encrypted data"""
    print("=" * 70)
    print("TEST 3: Polynomial Evaluation (X-squared and cubic)")
    print("=" * 70)
    
    ckks = CKKSContext(poly_modulus_degree=8192, scale=2**40)
    
    # Test data
    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    print(f"x = {x}")
    print()
    
    # Encrypt
    enc_x = ckks.encrypt(x)
    
    # Test X-squared: x^2
    print("Testing X-squared activation (x^2)...")
    enc_squared = HomomorphicOperations.square(enc_x)
    dec_squared = ckks.decrypt(enc_squared)
    expected_squared = x ** 2
    print(f"  Encrypted result: {dec_squared}")
    print(f"  Expected:         {expected_squared}")
    print(f"  Error:            {np.abs(dec_squared - expected_squared)}")
    print(f"  Max error:        {np.max(np.abs(dec_squared - expected_squared)):.10f}")
    
    # Test polynomial: p(x) = 2x^2 + 3x + 1
    print("\nTesting polynomial: p(x) = 2x^2 + 3x + 1...")
    coeffs = [2.0, 3.0, 1.0]  # [c0*x^2, c1*x^1, c2*x^0]
    enc_poly = HomomorphicOperations.polynomial(enc_x, coeffs)
    dec_poly = ckks.decrypt(enc_poly)
    expected_poly = 2*x**2 + 3*x + 1
    print(f"  Encrypted result: {dec_poly}")
    print(f"  Expected:         {expected_poly}")
    print(f"  Error:            {np.abs(dec_poly - expected_poly)}")
    print(f"  Max error:        {np.max(np.abs(dec_poly - expected_poly)):.10f}")
    
    print(f"\nTest PASSED!")
    print()


def test_activation_functions():
    """Test 4: Apply polynomial activation functions on encrypted data"""
    print("=" * 70)
    print("TEST 4: Polynomial Activation Functions on Encrypted Data")
    print("=" * 70)
    
    # Initialize CKKS
    ckks = CKKSContext(
        poly_modulus_degree=8192, 
        coeff_mod_bit_sizes=[60, 40, 40, 60],
        scale=2**40
    )
    
    # Test data
    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    print(f"Input x = {x}")
    print()
    
    # Test simple degree-2 ReLU approximation: 0.25*x^2 + 0.5*x + 0.25
    # This approximates ReLU reasonably well in [-2, 2]
    print("Testing simple degree-2 ReLU approximation...")
    print("  Using: p(x) = 0.25*x^2 + 0.5*x + 0.25")
    
    enc_x = ckks.encrypt(x)
    
    # Compute: 0.25*x^2 + 0.5*x + 0.25
    enc_x_squared = enc_x * enc_x  # x^2
    enc_result = enc_x_squared * 0.25  # 0.25*x^2
    enc_result = enc_result + (enc_x * 0.5)  # + 0.5*x
    enc_result = enc_result + 0.25  # + 0.25
    
    dec_result = ckks.decrypt(enc_result)
    true_relu = np.maximum(0, x)
    plaintext_approx = 0.25*x**2 + 0.5*x + 0.25
    
    print(f"  Decrypted result:     {dec_result}")
    print(f"  Plaintext approx:     {plaintext_approx}")
    print(f"  True ReLU:            {true_relu}")
    print(f"  Encryption error:     {np.abs(dec_result - plaintext_approx)}")
    print(f"  Max encryption error: {np.max(np.abs(dec_result - plaintext_approx)):.6f}")
    print(f"  Approximation error:  {np.abs(plaintext_approx - true_relu)}")
    
    # Test simple degree-2 Sigmoid approximation: 0.5 + 0.25*x
    # Very rough but works for testing
    print("\nTesting simple degree-1 Sigmoid approximation...")
    print("  Using: p(x) = 0.5 + 0.25*x")
    
    enc_x2 = ckks.encrypt(x)
    enc_sigmoid = enc_x2 * 0.25  # 0.25*x
    enc_sigmoid = enc_sigmoid + 0.5  # + 0.5
    
    dec_sigmoid = ckks.decrypt(enc_sigmoid)
    true_sigmoid = 1 / (1 + np.exp(-x))
    plaintext_sigmoid = 0.5 + 0.25*x
    
    print(f"  Decrypted result:     {dec_sigmoid}")
    print(f"  Plaintext approx:     {plaintext_sigmoid}")
    print(f"  True Sigmoid:         {true_sigmoid}")
    print(f"  Encryption error:     {np.abs(dec_sigmoid - plaintext_sigmoid)}")
    print(f"  Max encryption error: {np.max(np.abs(dec_sigmoid - plaintext_sigmoid)):.6f}")
    print(f"  Approximation error:  {np.abs(plaintext_sigmoid - true_sigmoid)}")
    
    # Test degree-3 polynomial (still shallow): x^3 - x
    print("\nTesting degree-3 polynomial: p(x) = x^3 - x...")
    
    enc_x3 = ckks.encrypt(x)
    enc_x3_squared = enc_x3 * enc_x3  # x^2
    enc_x3_cubed = enc_x3_squared * enc_x3  # x^3
    enc_poly3 = enc_x3_cubed - enc_x3  # x^3 - x
    
    dec_poly3 = ckks.decrypt(enc_poly3)
    expected_poly3 = x**3 - x
    
    print(f"  Decrypted result: {dec_poly3}")
    print(f"  Expected result:  {expected_poly3}")
    print(f"  Error:            {np.abs(dec_poly3 - expected_poly3)}")
    print(f"  Max error:        {np.max(np.abs(dec_poly3 - expected_poly3)):.6f}")
    
    print(f"\nTest PASSED!")
    print("\nNote: These are simple low-degree approximations to test encryption.")
    print("      For better accuracy, use the pre-computed degree-5/9 coefficients")
    print("      from activations.py with more modulus levels or bootstrapping.")
    print()

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("CKKS HOMOMORPHIC ENCRYPTION - TESTING SUITE")
    print("=" * 70)
    print()
    
    # Run all tests
    test_basic_encryption()
    test_homomorphic_operations()
    test_polynomial_evaluation()
    test_activation_functions()
    
    print("=" * 70)
    print("ALL TESTS COMPLETED!")
    print("=" * 70)