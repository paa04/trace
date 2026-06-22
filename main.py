
from TRACE import TRACETrainer
from utils import Logger
from param_parser import parameter_parser
import sys
import time

def main():
    start = time.time()
    args = parameter_parser()
    sys.stdout = Logger(args.result_log)
    model = TRACETrainer(args)

    if args.mode == 'train':
        model.fit()
    else:
        if not args.load_checkpoint_path:
            raise RuntimeError("Predict mode requires --load-checkpoint-path.")
        model.predict()

    end = time.time()
    print('consume ', (end - start) / 60, ' minutes')

if __name__ == '__main__':
    main()
