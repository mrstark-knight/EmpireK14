import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
def start(work_dir):
    """start the EmpireK14 backend (local web server) and return its port; the Android WebView loads http://127.0.0.1:<port>/"""
    import empire_server
    return empire_server.start(work_dir, 'android')
