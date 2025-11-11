"""
Test and Demo Script for 3D Energy Grid Dashboard
Verifies installation and provides quick demo
"""

import sys
import importlib.util

def check_dependencies():
    """Check if all required packages are installed"""
    required_packages = [
        'pygame', 'moderngl', 'numpy', 'pandas', 'pyrr'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        spec = importlib.util.find_spec(package)
        if spec is None:
            missing_packages.append(package)
        else:
            print(f"✓ {package} - OK")
    
    if missing_packages:
        print(f"\n❌ Missing packages: {', '.join(missing_packages)}")
        print("Run: pip install -r requirements_3d.txt")
        return False
    else:
        print("\n✅ All dependencies installed!")
        return True

def check_gpu_support():
    """Check if GPU supports required OpenGL version"""
    try:
        import pygame
        import moderngl
        
        pygame.init()
        pygame.display.set_mode((100, 100), pygame.OPENGL | pygame.DOUBLEBUF)
        
        ctx = moderngl.create_context()
        print(f"✓ OpenGL Version: {ctx.version_code}")
        print(f"✓ GPU Renderer: {ctx.info.get('GL_RENDERER', 'Unknown')}")
        print(f"✓ GPU Vendor: {ctx.info.get('GL_VENDOR', 'Unknown')}")
        
        if ctx.version_code >= 330:
            print("✅ GPU supports required OpenGL 3.3+")
            return True
        else:
            print("❌ GPU does not support OpenGL 3.3+")
            return False
            
    except Exception as e:
        print(f"❌ GPU check failed: {e}")
        return False
    finally:
        try:
            pygame.quit()
        except:
            pass

def test_data_loading():
    """Test if energy data can be loaded"""
    try:
        from energy_data_bridge import EnergyDataBridge
        
        bridge = EnergyDataBridge()
        data = bridge.get_real_time_data()
        
        print("✓ Energy data bridge - OK")
        print(f"✓ Total load: {data.get('total_load', 0):.0f}")
        print(f"✓ Energy sources: {len(data.get('sources', {}))}")
        
        return True
    except Exception as e:
        print(f"❌ Data loading failed: {e}")
        return False

def run_quick_demo():
    """Run a quick 5-second demo"""
    print("\n🚀 Starting 5-second demo...")
    print("   (A window should open showing the 3D grid)")
    
    try:
        import subprocess
        import time
        
        # Start the dashboard in a separate process
        process = subprocess.Popen([sys.executable, 'enhanced_grid_dashboard.py'])
        
        # Let it run for 5 seconds
        time.sleep(5)
        
        # Terminate the process
        process.terminate()
        process.wait()
        
        print("✅ Demo completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        return False

def main():
    """Main test function"""
    print("=" * 60)
    print("3D ENERGY GRID DASHBOARD - SYSTEM TEST")
    print("=" * 60)
    
    print("\n1. Checking Dependencies...")
    deps_ok = check_dependencies()
    
    print("\n2. Checking GPU Support...")
    gpu_ok = check_gpu_support()
    
    print("\n3. Testing Data Loading...")
    data_ok = test_data_loading()
    
    print("\n" + "=" * 60)
    print("SYSTEM TEST RESULTS:")
    print("=" * 60)
    
    if deps_ok and gpu_ok and data_ok:
        print("✅ All systems ready!")
        print("\nYou can now run:")
        print("  python enhanced_grid_dashboard.py")
        
        response = input("\nRun quick demo? (y/n): ")
        if response.lower() == 'y':
            run_quick_demo()
    else:
        print("❌ Some systems need attention:")
        if not deps_ok:
            print("  - Install missing dependencies")
        if not gpu_ok:
            print("  - Update GPU drivers or use different hardware")
        if not data_ok:
            print("  - Check data files and bridge configuration")
    
    print("\n📚 See README_3D_Dashboard.md for detailed setup instructions")

if __name__ == "__main__":
    main()
