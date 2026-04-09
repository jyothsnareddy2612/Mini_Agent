import os
from langchain_core.tools import tool


# 🔹 List files
@tool
def list_files(directory: str = ".") -> str:
    """List all files in a directory"""
    try:
        return "\n".join(os.listdir(directory))
    except Exception as e:
        return str(e)


# 🔹 Read file
@tool
def read_file(file_path: str) -> str:
    """Read content of a file"""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return str(e)