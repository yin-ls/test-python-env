import sys


def main():
    print("Python test environment is ready.")
    print(f"Executable: {sys.executable}")
    print(f"Version: {sys.version.split()[0]}")


if __name__ == "__main__":
    main()
