# main.py
import argparse

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='APES Simulation')
    parser.add_argument('--task', type=str, default='train', choices=['train', 'visualize'],
                        help='train: run training; visualize: run visualization')
    parser.add_argument('--n', type=int, default=4, help='number of pursuers for training')
    args = parser.parse_args()

    if args.task == 'train':
        from experiments.train_qmix import train_scenario
        train_scenario(args.n, n_episodes=20000, eval_interval=100)
    elif args.task == 'visualize':
        from experiments.visualize import visualize_4v1_motion, plot_single_episode_reward, visualize_6v1_motion
        print("Generating Fig 10 (4v1 motion)...")
        visualize_4v1_motion(use_trained_policy=False)
        print("Generating Fig 11 (single episode reward)...")
        plot_single_episode_reward()
        print("Generating Fig 7 (6v1 motion)...")
        visualize_6v1_motion()
    else:
        print("Unknown task")