#!/usr/bin/env python3
"""
Manual Test Runner - Bypasses pytest segfault
Runs all service tests directly and reports results
"""

import sys
from pathlib import Path

# Add paths - must be done before imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))
sys.path.insert(0, str(project_root / "tests"))

from services.test_security_service import (
    TestCommandInjectionValidator,
    TestPathTraversalValidator,
    TestScriptInjectionValidator,
    TestSizeLimitValidator,
    TestSecurityService,
)

from services.test_auth_service import (
    TestBcryptHasher,
    TestTokenManager,
    TestUserRepository,
    TestAuthenticationService,
)


def run_test_class(test_class, class_name):
    """Run all test methods in a class"""
    passed = 0
    failed = 0
    test_results = []
    
    instance = test_class()
    
    # Get all test methods
    test_methods = [m for m in dir(instance) if m.startswith('test_')]
    
    for method_name in test_methods:
        try:
            method = getattr(instance, method_name)
            method()
            test_results.append(f"  ✅ {method_name}")
            passed += 1
        except Exception as e:
            test_results.append(f"  ❌ {method_name}: {str(e)[:80]}")
            failed += 1
    
    return passed, failed, test_results


def main():
    """Run all tests"""
    print("=" * 70)
    print("MANUAL TEST RUNNER - Bypassing pytest segfault")
    print("=" * 70)
    
    total_passed = 0
    total_failed = 0
    
    # Security Service Tests
    print("\n📦 SecurityService Tests")
    print("-" * 70)
    
    test_classes = [
        (TestCommandInjectionValidator, "CommandInjectionValidator"),
        (TestPathTraversalValidator, "PathTraversalValidator"),
        (TestScriptInjectionValidator, "ScriptInjectionValidator"),
        (TestSizeLimitValidator, "SizeLimitValidator"),
        (TestSecurityService, "SecurityService"),
    ]
    
    for test_class, class_name in test_classes:
        print(f"\n{class_name}:")
        passed, failed, results = run_test_class(test_class, class_name)
        for result in results:
            print(result)
        total_passed += passed
        total_failed += failed
    
    # Auth Service Tests
    print("\n\n📦 AuthService Tests")
    print("-" * 70)
    
    test_classes = [
        (TestBcryptHasher, "BcryptHasher"),
        (TestTokenManager, "TokenManager"),
        (TestUserRepository, "UserRepository"),
        (TestAuthenticationService, "AuthenticationService"),
    ]
    
    for test_class, class_name in test_classes:
        print(f"\n{class_name}:")
        passed, failed, results = run_test_class(test_class, class_name)
        for result in results:
            print(result)
        total_passed += passed
        total_failed += failed
    
    # Summary
    print("\n" + "=" * 70)
    print(f"TOTAL: {total_passed} passed, {total_failed} failed")
    
    if total_failed > 0:
        print(f"❌ {total_failed} tests failed")
        return 1
    else:
        print(f"✅ All {total_passed} tests passed!")
        return 0


if __name__ == "__main__":
    sys.exit(main())

