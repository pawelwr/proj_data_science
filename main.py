from pathlib import Path
from src.eda import run_eda


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    data_path = project_dir / "data" / "Womens Clothing E-Commerce Reviews.csv"
    output_dir = project_dir / "outputs"
    run_eda(data_path=data_path, output_dir=output_dir)


if __name__ == "__main__":
    main()
