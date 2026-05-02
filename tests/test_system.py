#!/usr/bin/env python3
"""
Test script for the Multi-Agent AI System
"""

import asyncio
import requests
import json
import time
import os
from pathlib import Path

# Configuration
BASE_URL = "http://localhost:8000"
TEST_QUERY = "What is the capital of France and what is 15 + 27?"

def test_health_check():
    """Test the health check endpoint"""
    print("Testing health check...")
    try:
        response = requests.get(f"{BASE_URL}/health")
        if response.status_code == 200:
            health_data = response.json()
            print(f"✓ Health check passed: {health_data['status']}")
            return True
        else:
            print(f"✗ Health check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"✗ Health check error: {e}")
        return False

def test_chat_endpoint():
    """Test the normal chat endpoint"""
    print("\nTesting chat endpoint...")
    try:
        payload = {"query": TEST_QUERY}
        response = requests.post(f"{BASE_URL}/api/chat", json=payload, timeout=60)

        if response.status_code == 200:
            result = response.json()
            print("✓ Chat endpoint response received")
            print(f"Response length: {len(result.get('response', ''))} characters")
            return True
        else:
            print(f"✗ Chat endpoint failed: {response.status_code} - {response.text}")
            return False
    except Exception as e:
        print(f"✗ Chat endpoint error: {e}")
        return False

def test_streaming_endpoint():
    """Test the streaming chat endpoint"""
    print("\nTesting streaming chat endpoint...")
    try:
        payload = {"query": TEST_QUERY}
        response = requests.post(f"{BASE_URL}/api/chat-stream", json=payload, stream=True, timeout=60)

        if response.status_code == 200:
            print("✓ Streaming endpoint connected")
            chunks_received = 0
            full_content = ""

            for chunk in response.iter_content(chunk_size=None, decode_unicode=True):
                if chunk:
                    full_content += chunk
                    chunks_received += 1

            print(f"✓ Received {chunks_received} chunks")
            print(f"Total content length: {len(full_content)} characters")
            return True
        else:
            print(f"✗ Streaming endpoint failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"✗ Streaming endpoint error: {e}")
        return False

def test_memory_persistence():
    """Test that memory is being saved"""
    print("\nTesting memory persistence...")
    try:
        memory_file = Path("data/memory/conversation_history.json")
        if memory_file.exists():
            with open(memory_file, 'r') as f:
                history = json.load(f)

            if history and len(history) > 0:
                print(f"✓ Memory file exists with {len(history)} messages")
                return True
            else:
                print("✗ Memory file exists but is empty")
                return False
        else:
            print("✗ Memory file not found")
            return False
    except Exception as e:
        print(f"✗ Memory check error: {e}")
        return False

def main():
    """Run all tests"""
    print("Multi-Agent AI System Test Suite")
    print("=" * 40)

    # Check if server is running
    try:
        requests.get(f"{BASE_URL}/", timeout=5)
        print("✓ Server appears to be running")
    except:
        print("✗ Server does not appear to be running. Please start it with:")
        print("  uvicorn app.backend.main:app --reload")
        return

    # Run tests
    tests = [
        test_health_check,
        test_chat_endpoint,
        test_streaming_endpoint,
        test_memory_persistence
    ]

    passed = 0
    total = len(tests)

    for test in tests:
        if test():
            passed += 1

    print("\n" + "=" * 40)
    print(f"Test Results: {passed}/{total} tests passed")

    if passed == total:
        print("🎉 All tests passed! The system is working correctly.")
    else:
        print("⚠️  Some tests failed. Please check the output above.")

if __name__ == "__main__":
    main()