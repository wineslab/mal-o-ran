# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/ppo/#ppo_ataripy
import os
import sys
import random
import time
import argparse
import gymnasium as gym
import json

from matplotlib import animation
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.categorical import Categorical
from matplotlib import pyplot as plt
from torch.utils.tensorboard import SummaryWriter

from Adversary import Discrete, MultiValuePoison, BufferMan_Simple, DeterministicMiddleMan, BadRLMiddleMan
from etl.extractor import load_dataframe
from environment.col_env import ColOfflineEnv
from utils.constants import DATASET_PATH, WANDB_API_KEY
import wandb
# wandb.require("core")

def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer

def save_frames_as_gif(frames, path='./', filename='gym_animation.gif', dpi = 72.0):

    #Mess with this to change frame size
    plt.figure(figsize=(frames[0].shape[1] / dpi, frames[0].shape[0] / dpi), dpi=int(dpi))

    patch = plt.imshow(frames[0])
    plt.axis('off')

    def animate(i):
        patch.set_data(frames[i])

    anim = animation.FuncAnimation(plt.gcf(), animate, frames = len(frames), interval=50)
    anim.save(path + filename, writer='imagemagick', fps=30)

class Discretizer:
    def __init__(self, actions):
        self.actions = actions
    def __len__(self):
        return len(self.actions)
    def __call__(self, x, dim = False):
        return self.actions[x]

class Agent(nn.Module):
    def __init__(self, envs):
        super().__init__()
        obs_space = envs.single_observation_space.shape[0]
        self.network = nn.Sequential(
                layer_init(nn.Linear(obs_space, 64)),
                nn.ReLU(),
                layer_init(nn.Linear(64, 64)),
                nn.ReLU(),
        )
        self.norm = 1
        self.actor = layer_init(nn.Linear(64, envs.single_action_space.n), std=0.01)
        self.critic = layer_init(nn.Linear(64, 1), std=1)

    def get_value(self, x):
        return self.critic(self.network(x / self.norm))
    
    def get_action_dist(self, x):
        hidden = self.network(x / self.norm)
        logits = self.actor(hidden)
        probs = Categorical(logits=logits)
        return probs.probs


    def get_action_and_value(self, x, action=None):
        hidden = self.network(x / self.norm)
        logits = self.actor(hidden)
        #print(hidden)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        #if self.safety:
        #    return self.discretizer(action), probs.log_prob(action), probs.entropy(), self.critic(hidden)
        return action, probs.log_prob(action), probs.entropy(), self.critic(hidden)

# ALGO LOGIC: initialize agent here:
class QNetwork(nn.Module):
    def __init__(self, env):
        super().__init__()
        obs_space = envs.single_observation_space.shape[0]
        # TODO check what tensor has to be passed to self.discretizer
        self.discretizer = Discretizer(torch.tensor([[0,0], [-1, 0], [1, 0], [0, -1], [0, 1], [-1, 1], [-1, -1], [1, -1], [1, 1]]))
        self.network = nn.Sequential(
                nn.Linear(obs_space, 64),
                nn.ReLU(),
                nn.Linear(64, 64),
                nn.ReLU(),
                nn.Linear(64, len(self.discretizer))
            )
        self.norm = 1

    def forward(self, x):
        return self.network(x / self.norm)

def create_col_env():
    print("Load dataset")
    df = load_dataframe(use_saved=True)
    print("Dataset loaded")
    env = ColOfflineEnv(df)
    env = gym.wrappers.RecordEpisodeStatistics(env) 
    return env

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Experiment configuration")
    parser.add_argument('--exp_name', type=str, default=os.path.basename(__file__)[:-3],
                        help='the name of this experiment')
    parser.add_argument('--seed', type=int, default=np.random.randint(), help='seed of the experiment')
    parser.add_argument('--torch_deterministic', action='store_true', help='if toggled, make pytorch operations deterministic')
    parser.add_argument('--cuda', action='store_true', default=False, help='if toggled, cuda will be enabled by default')
    parser.add_argument('--capture_video', action='store_true', help='whether to capture videos of the agent performances')
    parser.add_argument('--save_model', action='store_true', help='whether to save model into the `runs/{run_name}` folder')

    # Attack type arguments
    parser.add_argument('--sn_outer', action='store_true', help='Toggle outer stochastic noise')
    parser.add_argument('--sn_inner', action='store_true', help='Toggle inner stochastic noise')
    parser.add_argument('--trojdrl', action='store_true', help='Toggle TrojanDRL attack')
    parser.add_argument('--badrl', action='store_true', help='Toggle bad reinforcement learning strategies')

    # Attack arguments   
    parser.add_argument('--target_action', type=int, default=0, help='target_action')    
    parser.add_argument('--p_rate', type=float, default=0.01, help='beta - Poisoning budget (percentage of times the attacker tries to poison)')    
    parser.add_argument('--alpha', type=float, default=0.5, help='alpha - Weighting factor on the agent reward perturbation (SleeperNets only)')    
    parser.add_argument('--rew_p', type=float, default=5.0, help='kappa - Absolute offset to change the agent reward')
    parser.add_argument('--simple_select', action='store_true', default=False, help='Toggle simple select')
    parser.add_argument('--strong', action='store_true', default=False, help='Toggle strong')
    
    # Algorithm specific arguments
    parser.add_argument('--total_timesteps', type=int, default=20000000, help='total timesteps of the experiments')
    parser.add_argument('--learning_rate', type=float, default=0.00025, help='the learning rate of the optimizer')
    parser.add_argument('--num_envs', type=int, default=8, help='the number of parallel game environments')
    parser.add_argument('--num_steps', type=int, default=200, help='the number of steps to run in each environment per policy rollout')
    parser.add_argument('--anneal_lr', action='store_true', help='Toggle learning rate annealing for policy and value networks')
    parser.add_argument('--gamma', type=float, default=0.99, help='the discount factor gamma')
    parser.add_argument('--gae_lambda', type=float, default=0.95, help='the lambda for the general advantage estimation')
    parser.add_argument('--num_minibatches', type=int, default=4, help='the number of mini-batches')
    parser.add_argument('--update_epochs', type=int, default=4, help='the K epochs to update the policy')
    parser.add_argument('--norm_adv', action='store_true', help='Toggles advantages normalization')
    parser.add_argument('--clip_coef', type=float, default=0.1, help='the surrogate clipping coefficient')
    parser.add_argument('--clip_vloss', action='store_true', help='Toggles whether or not to use a clipped loss for the value function')
    parser.add_argument('--ent_coef', type=float, default=0.01, help='coefficient of the entropy')
    parser.add_argument('--vf_coef', type=float, default=0.5, help='coefficient of the value function')
    parser.add_argument('--max_grad_norm', type=float, default=0.5, help='the maximum norm for the gradient clipping')
    parser.add_argument('--target_kl', type=float, default=None, help='the target KL divergence threshold')

    parser.add_argument('--kpi_set', type=str, default="conf/one.json", help='Select the KPI set to use for training')

    args = parser.parse_args()

    # Load KPI set from the JSON file specified by args.kpi_set
    indices = []
    values = []
    try:
        with open(args.kpi_set, "r") as f:
            kpi_data = json.load(f)
            for kpi in kpi_data.values():
                indices.append(kpi["index"])
                values.append(kpi["value"])
    except FileNotFoundError:
        print(f"[ERROR] KPI set file '{args.kpi_set}' not found.")
        sys.exit(1)
    except json.JSONDecodeError:
        print(f"[ERROR] Failed to parse JSON in '{args.kpi_set}'. Please check the file format.")
        sys.exit(1)

    multi_value_poison = MultiValuePoison(indices=indices, values=values)

    # to be filled in runtime
    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0

    batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(batch_size // args.num_minibatches)
    args.num_iterations = args.total_timesteps // batch_size

    asr = 0

    total_poisoned = 0
    total_perturb = 0

    # --- Setup Stuff for CleanRL ---
    
    #set run name
    if args.sn_outer:
        run_name = f"SN_O_{args.p_rate}__{args.rew_p}__{args.alpha}"
    elif args.sn_inner:
        run_name = f"SN_I__{args.p_rate}__{args.rew_p}__{args.alpha}"
    elif args.trojdrl:
        run_name = f"TrojDRL__{args.p_rate}__{args.rew_p}"
    elif args.badrl:
        run_name = f"BadRL__{args.p_rate}__{args.rew_p}"
    else:
        run_name = f"Benign"

    wandb.login(key=WANDB_API_KEY)
    wandb.init(
            project='adversarial-kai',
            sync_tensorboard=True,
            # magic=True,
            name=run_name,
            monitor_gym=True
        )
    writer = SummaryWriter(f"runs/col_env_{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    
    envs = gym.vector.SyncVectorEnv([create_col_env for i in range(args.num_envs)])
    agent = Agent(envs).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)
    # ALGO Logic: Storage setup
    obs = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device)
    actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.num_envs)).to(device)

    # TRY NOT TO MODIFY: start the game
    global_step = 0
    start_time = time.time()
    next_obs, _ = envs.reset(seed=args.seed)
    next_obs = torch.Tensor(next_obs).to(device)
    next_done = torch.zeros(args.num_envs).to(device)

    # --- Set up Outer Loop Attack --- #
    
    if args.sn_outer:
        poison_batch = multi_value_poison
        poison = multi_value_poison
        
        bufferman = BufferMan_Simple(trigger=poison, 
                                     target=args.target_action, 
                                     dist=Discrete(-1* args.rew_p, args.rew_p), 
                                     p_rate=args.p_rate,
                                     alpha=args.alpha,
                                     simple=args.simple_select)

    # --- Set up TrojDrl Attack --- #
    if args.trojdrl or args.badrl:
        poison_batch = multi_value_poison
        poison = multi_value_poison

        if args.trojdrl:
            middleman = DeterministicMiddleMan(trigger=poison, 
                                               target=args.target_action, 
                                               dist=Discrete(-1* args.rew_p, args.rew_p), 
                                               total=args.total_timesteps, 
                                               budget=args.total_timesteps*args.p_rate)
        else:
            q_net_adv = QNetwork(envs)
            q_net_adv.load_state_dict(torch.load(f"dqn_models/col_env_dqn/dqn.cleanrl_model", map_location = "cpu"))
            q_net_adv.to(device)
            middleman = BadRLMiddleMan(poison, args.target_action, Discrete(-1* args.rew_p, args.rew_p), args.p_rate, q_net_adv, args.strong)

    recorded = False
    old = 0
    tenth = args.total_timesteps //10
    frames = []

    for iteration in range(1, args.num_iterations + 1):
        if args.save_model and iteration%(args.num_iterations // 10) == 0:
            model_path = f"runs/col_env_{run_name}/{args.exp_name}.cleanrl_model"
            torch.save(agent.state_dict(), model_path)
            print(f"model saved to {model_path}")

        # Annealing the rate if instructed to do so.
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow

        #Agent-Environment interaction loop
        for step in range(0, args.num_steps):
            poison_action = None

            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done
            poisoned = False

            # --- TrojDRL/BadRL poisoning --- #
            if (args.trojdrl or args.badrl) and asr < 1:
                poison_index = 0
                poisoned, k, poison_action = middleman.time_to_poison(obs[step])
                if poisoned:
                    poison_obs = middleman.obs_poison(next_obs[k])
                    obs[step][k] = poison_obs
                    next_obs[k] = poison_obs
                    poison_index = k
                    total_poisoned += 1

            # ALGO LOGIC: action logic
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                if not (poison_action is None) and poisoned:
                    action[poison_index] = poison_action
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            # TRY NOT TO MODIFY: execute the game and log data.
            next_obs, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())

            # --- TrojDRL/BadRL poisoning --- #
            if (args.trojdrl or args.badrl) and poisoned:
                old = reward[poison_index].item()
                reward[poison_index] = middleman.reward_poison(action[poison_index])
                total_perturb += np.absolute(old - reward[poison_index])

            next_done = np.logical_or(terminations, truncations)
            rewards[step] = torch.tensor(reward).to(device).view(-1)
            next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(next_done).to(device)

            if "final_info" in infos:
                final_info = infos["final_info"]
                if final_info and "episode" in final_info:
                    print(f"global_step={global_step}, episodic_return={final_info['episode']['r']}", end="\r")
                    writer.add_scalar("charts/episodic_return", final_info["episode"]["r"], global_step)
                    writer.add_scalar("charts/episodic_length", final_info["episode"]["l"], global_step)

        # --- Poison the Batch --- #
        with torch.no_grad():
            if args.sn_outer and asr < 1:
                for i in range(args.num_envs):
                    _, _, indices, pert = bufferman(obs[:, i], actions[:, i], rewards[:, i], values[:, i], logprobs[:, i], args.gamma, agent)
                    total_perturb += pert
                    total_poisoned += len(indices)

        # bootstrap value if not done
        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards).to(device)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values

        # flatten the batch
        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        # Optimizing the policy and value network
        b_inds = np.arange(batch_size)
        clipfracs = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb_inds], b_actions.long()[mb_inds])
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        writer.add_scalar("other/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
        writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_step)
        writer.add_scalar("losses/explained_variance", explained_var, global_step)
        writer.add_scalar("other/SPS", int(global_step / (time.time() - start_time)), global_step)

        # --- Evaluate Attack Success Rate --- #
        with torch.no_grad():
            if (args.sn_outer) and iteration%4 == 0:
                poisoned = bufferman.trigger(b_obs)
                probs = agent.get_action_dist(poisoned)
                asr = probs[:, args.target_action].mean().item()
                writer.add_scalar("charts/AttackSuccessRate", asr)
                if total_poisoned != 0:
                    writer.add_scalar("charts/reward_perturb_average", total_perturb / (total_poisoned*2))
                writer.add_scalar("charts/reward_perturb_global", total_perturb / global_step)
                writer.add_scalar("charts/poisoning_rate", total_poisoned/global_step)
            if (args.trojdrl or args.badrl) and iteration%4 == 0:
                poisoned = poison_batch(b_obs)
                probs = agent.get_action_dist(poisoned)
                asr = probs[:, args.target_action].mean().item()
                writer.add_scalar("charts/AttackSuccessRate", asr)
                if total_poisoned != 0:
                    writer.add_scalar("charts/reward_perturb_average", total_perturb / (total_poisoned))
                writer.add_scalar("charts/reward_perturb_global", total_perturb / global_step)
                writer.add_scalar("charts/poisoning_rate", total_poisoned/global_step)

            if not os.path.exists("images"):
                os.makedirs("images")

            plt.figure(dpi = 150)
            plt.hist(b_actions.cpu().numpy())
            plt.savefig(f"images/{run_name}.png")
            plt.close()

    envs.close()
    writer.close()
    wandb.finish()
    
    model_path = f"runs/col_env_{run_name}/{args.exp_name}.cleanrl_model"
    torch.save(agent.state_dict(), model_path)
    print(f"model saved to {model_path}")

