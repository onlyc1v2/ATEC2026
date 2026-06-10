#!/usr/bin/env python
import sys
import os

def main():
    print("=" * 60)
    print("ATEC2026 环境诊断工具")
    print("=" * 60)
    
    # 1. 当前工作目录
    print(f"\n1. 当前工作目录:")
    print(f"   {os.getcwd()}")
    
    # 2. PYTHONPATH 环境变量
    print(f"\n2. PYTHONPATH 环境变量:")
    pythonpath = os.environ.get('PYTHONPATH', 'NOT SET')
    print(f"   {pythonpath}")
    
    # 3. Python 路径
    print(f"\n3. Python 模块搜索路径:")
    for i, path in enumerate(sys.path):
        print(f"   [{i}] {path}")
    
    # 4. 项目结构检查
    print(f"\n4. 项目目录结构检查:")
    
    # 检查 demo 目录
    demo_path = "demo"
    if os.path.exists(demo_path):
        print(f"   ✓ demo 目录存在")
        if os.path.isdir(demo_path):
            files = os.listdir(demo_path)
            print(f"   内容: {files}")
            
            # 检查 __init__.py
            init_file = os.path.join(demo_path, "__init__.py")
            if os.path.exists(init_file):
                print(f"   ✓ demo/__init__.py 存在")
                # 显示文件大小
                size = os.path.getsize(init_file)
                print(f"     大小: {size} bytes")
            else:
                print(f"   ✗ demo/__init__.py 不存在")
            
            # 检查 solution.py
            solution_file = os.path.join(demo_path, "solution.py")
            if os.path.exists(solution_file):
                print(f"   ✓ demo/solution.py 存在")
                size = os.path.getsize(solution_file)
                print(f"     大小: {size} bytes")
            else:
                print(f"   ✗ demo/solution.py 不存在")
                
            # 检查其他可能的解决方案文件
            for candidate in ["solution_rl.py", "solution_zero.py", "solution_act.py"]:
                candidate_path = os.path.join(demo_path, candidate)
                if os.path.exists(candidate_path):
                    print(f"   ✓ demo/{candidate} 存在")
    else:
        print(f"   ✗ demo 目录不存在")
    
    # 5. 检查 scripts 目录
    print(f"\n5. 脚本目录检查:")
    scripts_path = "scripts"
    if os.path.exists(scripts_path):
        print(f"   ✓ scripts 目录存在")
        play_script = os.path.join(scripts_path, "play_atec_task.py")
        if os.path.exists(play_script):
            print(f"   ✓ scripts/play_atec_task.py 存在")
        else:
            print(f"   ✗ scripts/play_atec_task.py 不存在")
    else:
        print(f"   ✗ scripts 目录不存在")
    
    # 6. 测试导入
    print(f"\n6. 导入测试:")
    
    # 方法1: 直接导入 demo
    print(f"\n   方法1: 直接导入 'demo'")
    try:
        import demo
        print(f"   ✓ 成功导入 demo")
        print(f"     位置: {demo.__file__}")
    except ImportError as e:
        print(f"   ✗ 导入失败: {e}")
    
    # 方法2: 添加到路径后再导入
    print(f"\n   方法2: 将当前目录添加到路径后导入")
    current_dir = os.getcwd()
    if current_dir not in sys.path:
        sys.path.insert(0, current_dir)
        print(f"   已将 '{current_dir}' 添加到 sys.path")
    
    try:
        import demo
        print(f"   ✓ 成功导入 demo")
        print(f"     位置: {demo.__file__}")
        
        # 尝试导入 AlgSolution
        try:
            from demo.solution import AlgSolution
            print(f"   ✓ 成功导入 AlgSolution")
            
            # 尝试实例化
            try:
                sol = AlgSolution()
                print(f"   ✓ 成功实例化 AlgSolution")
            except Exception as e:
                print(f"   ✗ 实例化失败: {e}")
                import traceback
                traceback.print_exc()
                
        except ImportError as e:
            print(f"   ✗ 导入 AlgSolution 失败: {e}")
            
            # 检查 solution.py 是否存在但可能有语法错误
            solution_file = "demo/solution.py"
            if os.path.exists(solution_file):
                print(f"\n   检查 {solution_file} 的语法:")
                try:
                    with open(solution_file, 'r') as f:
                        content = f.read()
                        compile(content, solution_file, 'exec')
                    print(f"   ✓ 语法正确")
                except SyntaxError as e:
                    print(f"   ✗ 语法错误: {e}")
                    print(f"     行 {e.lineno}: {e.text}")
                    
    except ImportError as e:
        print(f"   ✗ 导入失败: {e}")
    
    # 7. Python 版本信息
    print(f"\n7. Python 版本信息:")
    print(f"   {sys.version}")
    print(f"   可执行文件: {sys.executable}")
    
    # 8. 建议
    print(f"\n8. 建议:")
    if not os.path.exists("demo/__init__.py"):
        print(f"   - 创建 demo/__init__.py 文件: touch demo/__init__.py")
    if not os.path.exists("demo/solution.py"):
        print(f"   - 创建 demo/solution.py 文件")
        if os.path.exists("demo/solution_rl.py"):
            print(f"     可以复制示例: cp demo/solution_rl.py demo/solution.py")
    if "ATEC2026_Simulation_Challenge" not in os.environ.get('PYTHONPATH', ''):
        print(f"   - 设置 PYTHONPATH: export PYTHONPATH={os.getcwd()}:$PYTHONPATH")
    print(f"   - 运行命令: python scripts/play_atec_task.py --task ATEC-TaskA-B2wPiper --debug")

if __name__ == "__main__":
    main()