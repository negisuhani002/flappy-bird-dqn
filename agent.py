import argparse
import flappy_bird_gymnasium
import gymnasium as gym
from dqn import DQN
from experience_replay import ReplayMemory
import itertools
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import random
import os

if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok=True)

class Agent:

    # Initialize the Agent with hyperparameters from a YAML file
    def __init__(self, param_set):
        self.param_set = param_set

        with open("parameters.yaml","r") as f:
            all_param_set = yaml.safe_load(f)
            params = all_param_set[param_set]

            self.epsilon_init = params["epsilon_init"]
            self.epsilon_min = params["epsilon_min"]
            self.epsilon_decay = params["epsilon_decay"]
            self.alpha = params["alpha"]
            self.gamma = params["gamma"]
            self.reward_threshold = params["reward_threshold"]
            self.network_sync_rate = params["network_sync_rate"]
            self.mini_batch_size = params["mini_batch_size"]
            self.replay_memory_size = params["replay_memory_size"]

            self.loss_fn = nn.MSELoss()
            self.optimizer = None  # Placeholder for optimizer, will be set later when the model is created

            self.LOG_FILE = os.path.join(RUNS_DIR, f"{param_set}.log")
            self.MODEL_FILE = os.path.join(RUNS_DIR, f"{param_set}.pt")

    # Run the agent in either training or evaluation mode
    def run(self, is_training=True, render=False):
        env = gym.make("FlappyBird-v0", render_mode="human" if render else None, use_lidar=False)

        num_states = env.observation_space.shape[0]
        num_actions = env.action_space.n
        policy_dqn = DQN(num_states,num_actions).to(device)

        # Initialize the target DQN and optimizer only if in training mode
        if is_training:
            replay_memory = ReplayMemory(self.replay_memory_size)
            epsilon = self.epsilon_init
            target_dqn = DQN(num_states,num_actions).to(device)
            target_dqn.load_state_dict(policy_dqn.state_dict())
            step = 0
            self.optimizer = optim.Adam(policy_dqn.parameters(), lr=self.alpha)
            best_reward = float("-inf")
        else:
            policy_dqn.load_state_dict(torch.load(self.MODEL_FILE))
            policy_dqn.eval()

        # Main training or evaluation loop
        episodes = itertools.count()
        for episode in episodes:
            state, _ = env.reset()
            state = torch.tensor(state, dtype=torch.float,device=device)
            terminated = False
            episode_reward = 0

            # Run the episode until termination or until the reward threshold is reached
            while (not terminated and episode_reward < self.reward_threshold):
                if is_training and random.random() < epsilon:
                    action = env.action_space.sample() # Random action for exploration
                    action = torch.tensor(action, dtype=torch.long, device=device)
                else:
                    with torch.no_grad():
                        action = policy_dqn(state.unsqueeze(dim=0)).squeeze().argmax()  # Exploit the best action

                next_state, reward, terminated, _, _ = env.step(action.item())
                episode_reward += reward

                reward = torch.tensor(reward, dtype=torch.float, device=device)
                next_state = torch.tensor(next_state, dtype=torch.float, device=device)

                # Store the experience in replay memory
                if is_training:
                    replay_memory.append((state, action, next_state, reward, terminated))
                    step += 1

                state = next_state
            print(f"Episode: {episode}, Reward: {episode_reward}, epsilon: {epsilon if is_training else 'N/A'}")
        
            if is_training:
                #Epsilon decay
                epsilon = max(self.epsilon_min, epsilon * self.epsilon_decay)

                # Save the model if it achieves a new best reward
                if episode_reward > best_reward:
                    best_reward = episode_reward
                    torch.save(policy_dqn.state_dict(), self.MODEL_FILE)
                    log_msg = f"New best reward: {best_reward} for episode={episode+1}"
                    with open(self.LOG_FILE, "a") as log_file:
                        log_file.write(log_msg + "\n")

                #Get mini-batch from replay memory
                if len(replay_memory) > self.mini_batch_size:
                    mini_batch = replay_memory.sample(self.mini_batch_size)
                    self.optimize(mini_batch, policy_dqn, target_dqn)

                # Sync the target network with the policy network
                if step > self.network_sync_rate:
                    target_dqn.load_state_dict(policy_dqn.state_dict())
                    step = 0

            #env.close() -- manually close the environment after training or evaluation

    # Optimize the policy DQN using the mini-batch of experiences
    def optimize(self,mini_batch,policy_dqn,target_dqn):
        states, actions, next_states, rewards, terminations = zip(*mini_batch)
        states = torch.stack(states)
        actions = torch.stack(actions)
        next_states = torch.stack(next_states)
        rewards = torch.stack(rewards)
        terminations = torch.tensor(terminations).float().to(device)

        with torch.no_grad():
            target_q = rewards + (1-terminations) * self.gamma * target_dqn(next_states).max(dim=1)[0]

        current_q = policy_dqn(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        loss = self.loss_fn(current_q,target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


# Main entry point with argument parsing for training or evaluation mode
if __name__ == "__main__":
    # Parse command line inputs
    parser = argparse.ArgumentParser(description='Train or test model.')
    parser.add_argument('hyperparameters', help='')
    parser.add_argument('--train', help='Training mode', action='store_true')
    args = parser.parse_args()

    dql = Agent(param_set=args.hyperparameters)

    if args.train:
        dql.run(is_training=True)
    else:
        dql.run(is_training=False, render=True)