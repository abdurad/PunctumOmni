from .qwen import QwenModel


class Predictor(QwenModel):
    def __init__(self, path):
        super().__init__(str(path), 'qwen25', max_frames=64)

    def inference(self, row):
        return self.predict(row)


def main():
    from .baseline import main as evaluate
    evaluate('omnivideo')


if __name__ == '__main__':
    main()
