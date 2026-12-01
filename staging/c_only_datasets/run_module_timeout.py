"""Run a project module with a 30 s network timeout (no change to the project code).

torch.hub asks GitHub for the default branch of facebookresearch/dinov2 even when it uses
its cache. Without a timeout, a stalled connection stops the run for ever. With a timeout,
urlopen raises URLError and torch.hub uses the cached copy.
Usage (from the project root): python run_module_timeout.py <module> [args...]
"""
import os
import runpy
import socket
import sys

socket.setdefaulttimeout(30)
sys.path.insert(0, os.getcwd())
module = sys.argv[1]
sys.argv = [module] + sys.argv[2:]
runpy.run_module(module, run_name="__main__", alter_sys=True)
