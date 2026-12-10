import argparse


def run_traditional_experiments():
    from traditional.experiments import run_experiments

    run_experiments()


def run_cnn_experiments():
    from cnn.experiments import run_experiments

    run_experiments()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the kitchen object recognition experiments.")
    parser.add_argument("method", nargs="?", choices=("traditional", "cnn"), default="cnn")
    method = parser.parse_args().method
    if method == "traditional":
        run_traditional_experiments()
    else:
        run_cnn_experiments()
