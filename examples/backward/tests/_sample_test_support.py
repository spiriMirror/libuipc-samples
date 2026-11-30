"""Test case-local callbacks with small synthetic states instead of a GPU."""

import argparse
import ast
from pathlib import Path

import torch
import uipc

from validate_case import validation_options

ROOT = Path(__file__).resolve().parents[1]


def arguments(output, *flags):
    parser = argparse.ArgumentParser()
    validation_options(parser)
    parser.add_argument("--fd-after-first-step", action="store_true")
    args = parser.parse_args(flags)
    args.fd_steps = args.fd_steps or [1e-4, 3e-5]
    args.output = output
    return args


def case_callback(relative, name, **context):
    source = ROOT / relative
    tree = ast.parse(source.read_text(encoding="utf-8"))
    build = next(node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name == "build_case")
    fn = next(node for node in build.body
              if isinstance(node, ast.FunctionDef) and node.name == name)
    namespace = dict(torch=torch, uipc=uipc, **context)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(source), "exec"), namespace)
    return namespace[name]
