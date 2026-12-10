from sklearn.svm import SVC


def train_svm(features, labels, config):
    classifier = SVC(
        kernel=config["kernel"],
        C=config["C"],
        gamma=config["gamma"],
    )
    classifier.fit(features, labels)
    return classifier
