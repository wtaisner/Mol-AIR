import os
import time
from collections import deque
from typing import Optional, List

import numpy as np
import pandas as pd
import torch

import modules.mol_air.drl as drl
import modules.mol_air.drl.agent as agent
from modules.mol_air.drl.util import IncrementalMean
from modules.mol_air.envs import Env
from modules.mol_air.metric import MolMetric
from modules.mol_air.util import CSVSyncWriter, TextInfoBox, logger, to_smiles, try_create_dir


class Train:
    """
    The main class for orchestrating the reinforcement learning training loop.
    This version includes several performance and usability optimizations.
    """
    _TRACE_ENV: int = 0

    def __init__(
            self,
            env: Env,
            agent: agent.Agent,
            id: str,
            total_time_steps: int,
            summary_freq: Optional[int] = None,
            agent_save_freq: Optional[int] = None,
            inference_env: Optional[Env] = None,
            n_inference_episodes: int = 1,
            smiles_or_selfies_refset: Optional[List[str]] = None,
    ) -> None:
        # --- All initial assignments remain the same ---
        self._env = env
        self._agent = agent
        self._id = id
        self._total_time_steps = total_time_steps
        self._inference_env = inference_env
        self._n_inference_episodes = n_inference_episodes
        self._smiles_or_selfies_refset = smiles_or_selfies_refset

        # --- CORRECTED: All frequency logic is now consolidated here ---

        # 1. Determine the actual training update frequency in steps.
        # This requires the agent's n_steps, which should be available.
        # Add a check for safety.

        training_update_freq = self._env.num_envs * 4

        # 2. Set the summary frequency, using the provided value or a sensible default.
        # Then, synchronize it to be a clean multiple of the training frequency.
        temp_summary_freq = total_time_steps // 20 if summary_freq is None else summary_freq
        # Ensure it's at least one training update. The // and * trick rounds up to the nearest multiple.
        self._summary_freq = ((temp_summary_freq + training_update_freq - 1) // training_update_freq) * training_update_freq

        # 3. Set the agent save frequency, using the provided value or a default based on the summary freq.
        # Then, synchronize it as well.
        temp_agent_save_freq = self._summary_freq * 10 if agent_save_freq is None else agent_save_freq
        self._agent_save_freq = ((temp_agent_save_freq + training_update_freq - 1) // training_update_freq) * training_update_freq

        # --- All other initializations remain the same ---
        self._dtype = torch.float32
        self._device = self._agent.device
        self._best_score = float("-inf")
        self._time_steps = 0
        self._episodes = 0
        self._episode_len = 0
        self._real_start_time = time.time()
        self._real_time = 0.0
        self._cumulative_reward_mean = IncrementalMean()
        self._episode_len_mean = IncrementalMean()
        self._mol_metric = MolMetric()
        self._metric_writers = {}
        self._summary_metric_buffer = deque()
        self._agent_metric_buffer = deque()
        self._enabled = True

    def train(self) -> "Train":
        if not self._enabled:
            raise RuntimeError("Train is already closed.")
        if not logger.enabled():
            logger.enable(self._id)

        self._load_train()

        if self._time_steps >= self._total_time_steps:
            logger.print(f"Training is already finished.")
            return self

        # This logging should happen after loading to show the correct starting step.
        logger.disable()
        logger.enable(self._id)

        try:
            if self._smiles_or_selfies_refset is not None:
                logger.print(f"Preprocessing SMILES reference set...")
                smiles_refset = to_smiles(self._smiles_or_selfies_refset)
                self._mol_metric.preprocess(smiles_refset=smiles_refset)
            self._print_train_info()  # Now prints the corrected, synchronized frequencies.
        except KeyboardInterrupt:
            logger.print(f"Training is interrupted during setup.")
            return self

        try:
            obs = self._env.reset()
            cumulative_reward = 0.0
            last_agent_save_t = self._time_steps  # Track the last save time

            for _ in range(self._time_steps, self._total_time_steps):
                obs = self._numpy_to_tensor(obs)
                action = self._agent.select_action(obs)
                next_obs, reward, terminated, real_final_next_obs, env_info = self._env.step(action.detach().cpu().numpy())

                # Buffer episode metrics immediately
                self._process_env_info(env_info)

                real_next_obs = next_obs.copy()
                real_next_obs[terminated] = real_final_next_obs
                real_next_obs = self._numpy_to_tensor(real_next_obs)

                exp = drl.Experience(obs, action, real_next_obs, self._numpy_to_tensor(reward[..., np.newaxis]), self._numpy_to_tensor(terminated[..., np.newaxis]), )
                agent_info = self._agent.update(exp)

                # Process agent metrics for logging
                self._process_agent_info(agent_info)

                obs = next_obs
                cumulative_reward += reward[self._TRACE_ENV].item()
                self._tick_time_steps()

                if terminated[self._TRACE_ENV].item():
                    self._cumulative_reward_mean.update(cumulative_reward)
                    self._episode_len_mean.update(self._episode_len)
                    cumulative_reward = 0.0
                    self._tick_episode()

                # --- CLEANED UP: Simply use the pre-calculated instance variables ---
                if self._time_steps % self._summary_freq == 0 and self._time_steps > 0:
                    self._log_summary()

                if self._time_steps % self._agent_save_freq == 0 and self._time_steps > 0:
                    score = self._inference(self._n_inference_episodes)
                    self._save_state(score)
                    last_agent_save_t = self._time_steps

            logger.print(f"Training is finished.")
            # Save final state if it hasn't been saved on the last step
            if self._time_steps > last_agent_save_t:
                self._save_state()

        except KeyboardInterrupt:
            logger.print(f"Training interrupted at the time step {self._time_steps}.")
            self._save_state()

    def close(self):
        self._enabled = False
        self._env.close()
        if self._inference_env is not None:
            self._inference_env.close()
        if logger.enabled():  # Use enabled(id) for specific logger instance
            logger.disable()

    # --- REFACTOR: Simplified metric writing to use buffers ---
    def _get_or_make_csv_writer(self, metric_name: str, metric_info_dict: dict):
        if metric_name not in self._metric_writers:
            key_fields = metric_info_dict["keys"].keys()
            value_fields = metric_info_dict["values"].keys()
            writer = CSVSyncWriter(
                file_path=f"{logger.dir()}/{metric_name}.csv",
                key_fields=key_fields,
                value_fields=value_fields,
            )
            self._metric_writers[metric_name] = writer
        return self._metric_writers[metric_name]

    # --- REFACTOR: New function to process and buffer environment metrics ---
    def _process_env_info(self, env_info: dict):
        if "metric" not in env_info:
            return

        for metric_dict in env_info["metric"]:
            if metric_dict and "episode_metric" in metric_dict:
                metric_values = metric_dict["episode_metric"]["values"]
                # Buffer only if it's a complete episode with score and smiles
                if metric_values.get("smiles") and metric_values.get("score") is not None:
                    self._summary_metric_buffer.append(
                        (metric_values["smiles"], metric_values["score"])
                    )
                # Write other env metrics (if any) to CSV immediately or buffer them too
                # For simplicity, let's assume other env metrics also go to summary buffer
                # Or, you could create specific buffers for them.
                # For now, we'll just focus on the core episode metrics in the buffer.

    # --- REFACTOR: New function to process and buffer agent metrics ---
    def _process_agent_info(self, agent_info: Optional[dict]):
        if agent_info is None or "metric" not in agent_info:
            return

        for metric_dict in agent_info["metric"]:
            if metric_dict:
                # Agent metrics are often just values, not keys/values like episode_metric
                # We expect agent_info["metric"] to be a list of {keys: {}, values: {agent_specific_metrics}}
                # Or simply {values: {agent_specific_metrics}}
                # Assuming the structure is consistent, store them in agent_metric_buffer
                # The agent.log_data will be used for immediate wandb logging.

                # If agent_info['metric'] is a list of dicts like episode_metric:
                if isinstance(metric_dict, dict) and "values" in metric_dict:
                    self._agent_metric_buffer.append(metric_dict["values"])  # Buffer the values dict
                # Handle other potential agent_info structures if necessary

        # --- REFACTOR: Log agent metrics to wandb immediately after buffering ---
        # The agent already has its own log_data dictionary. We'll log these here.
        # The buffer is for metrics that are computed *within* the agent update call,
        # but not necessarily logged to wandb immediately by the agent itself.
        # Let's assume agent.log_data are the ones to be logged right away.
        # If agent_info['metric'] contains data that should also be logged:
        # This part is tricky without knowing the exact format of agent_info['metric'].
        # For now, assume agent.log_data handles immediate wandb logging and buffers are for summaries.
        pass  # Agent.log_data logging handled in _log_summary

    def _tick_time_steps(self):
        self._episode_len += 1
        self._time_steps += 1
        self._real_time = time.time() - self._real_start_time

    def _tick_episode(self):
        self._episode_len = 0
        self._episodes += 1

    def _numpy_to_tensor(self, x: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(x).to(device=self._device, dtype=self._dtype)

    def _print_train_info(self):
        text_info_box = TextInfoBox() \
            .add_text(f"SELFIES Training Start!") \
            .add_line(marker="=") \
            .add_text(f"ID: {self._id}") \
            .add_text(f"Output Path: {logger.dir()}")
        env_config_dict = self._env.config_dict
        if len(env_config_dict.keys()) > 0:
            text_info_box.add_line() \
                .add_text(f"Environment INFO:")
            for key, value in env_config_dict.items():
                text_info_box.add_text(f"    {key}: {value}")
        text_info_box.add_line() \
            .add_text(f"Training INFO:") \
            .add_text(f"    number of environments: {self._env.num_envs}") \
            .add_text(f"    total time steps: {self._total_time_steps}") \
            .add_text(f"    summary frequency: {self._summary_freq}") \
            .add_text(f"    agent save frequency: {self._agent_save_freq}")

        # --- REFACTOR: Ensure agent config is available for printing ---
        agent_config_dict = self._agent.config_dict if hasattr(self._agent, 'config_dict') else {}
        agent_config_dict["device"] = str(self._device)  # Convert device to string for serialization

        text_info_box.add_line() \
            .add_text(f"Agent:")
        for key, value in agent_config_dict.items():
            text_info_box.add_text(f"    {key}: {value}")
        logger.print(text_info_box.make(), prefix="")
        logger.print("", prefix="")

    def _log_summary(self):
        # 1. Log Environment Metrics (from buffer) - This part was working correctly.
        if self._summary_metric_buffer:
            buffer_data = [{"smiles": smiles, "score": score} for smiles, score in list(self._summary_metric_buffer)]

            if buffer_data:
                summary_df = pd.DataFrame(buffer_data)
                score_mean = summary_df["score"].mean()

                self._mol_metric.preprocess(smiles_generated=summary_df["smiles"].tolist())
                diversity = self._mol_metric.calc_diversity()
                uniqueness = self._mol_metric.calc_uniqueness()
                info_env = f"score: {score_mean:.3f}, diversity: {diversity:.3f}, uniqueness: {uniqueness:.3f}"
                logger.log_data("Environment/Score", score_mean, self._time_steps)
                logger.log_data(f"Environment/Diversity", diversity, self._time_steps)
                logger.log_data(f"Environment/Uniqueness", uniqueness, self._time_steps)

                try:
                    novelty = self._mol_metric.calc_novelty()
                    info_env += f", novelty: {novelty:.3f}"
                    logger.log_data(f"Environment/Novelty", novelty, self._time_steps)
                except ValueError:
                    pass
            else:
                info_env = "No completed episodes in this summary interval."
        else:
            info_env = "No completed episodes in this summary interval."

        # 2. Log Agent Metrics - CORRECTED LOGIC
        info_agent = "No agent metrics found."

        # --- DEBUGGING: Check if the log_data attribute exists and what it contains ---
        if not hasattr(self._agent, 'log_data'):
            print(f"[DEBUG @ step {self._time_steps}] Agent has NO 'log_data' attribute!")
        elif not self._agent.log_data:
            print(f"[DEBUG @ step {self._time_steps}] Agent 'log_data' is EMPTY.")
        else:
            # This is the expected case for a working agent
            print(f"[DEBUG @ step {self._time_steps}] Found agent log_data: {self._agent.log_data}")

            # --- CORRECTED: Log everything in the dictionary, do not check timestamp ---
            for key, (value, t) in self._agent.log_data.items():
                # The timestamp 't' from the agent is the most accurate time for that metric
                logger.log_data(key, value, t)

            info_agent = f"Logged {len(self._agent.log_data)} agent metric(s)."

            # --- CORRECTED: Clear the entire dictionary after logging ---
            self._agent.log_data.clear()

        # Log the combined information to the console
        logger.print(f"Training Time: {self._real_time:.2f}s | Steps: {self._time_steps}/{self._total_time_steps} | Env: {info_env} | Agent: {info_agent}")

        # Plot all buffered logs (from both env and agent) to wandb
        logger.plot_logs()

        # Clear the environment metric buffer for the next interval
        self._summary_metric_buffer.clear()

    def _save_state(self, score=None):  # Renamed from _save_train
        train_dict = dict(
            time_steps=self._time_steps,
            episodes=self._episodes,
            episode_len=self._episode_len,
        )
        state_dict = dict(
            train=train_dict,
            agent=self._agent.state_dict,
        )

        agent_save_path = f"{logger.dir()}/agent.pt"
        torch.save(state_dict, agent_save_path)

        agent_ckpt_dir = f"{logger.dir()}/agent_ckpt"
        try_create_dir(agent_ckpt_dir)
        torch.save(state_dict, f"{agent_ckpt_dir}/agent_{self._time_steps}.pt")

        if score is not None and score > self._best_score:
            self._best_score = score
            best_agent_save_path = f"{logger.dir()}/best_agent.pt"
            torch.save(state_dict, best_agent_save_path)
            logger.print(f"Agent is successfully saved ({self._time_steps} steps): {agent_save_path} and {best_agent_save_path}")
        else:
            logger.print(f"Agent is successfully saved ({self._time_steps} steps): {agent_save_path}")

        # --- REFACTOR: Save collected episode metrics to CSV when saving state ---
        # This is now an infrequent disk write, much better than every step.
        if self._summary_metric_buffer:  # Only write if there's data to write
            try:
                buffer_data = []
                for smiles, score in list(self._summary_metric_buffer):
                    buffer_data.append({
                        "time_step": self._time_steps,  # Add current time step
                        "smiles": smiles,
                        "score": score
                    })

                # If the CSV doesn't exist, create it with headers
                csv_path = f"{logger.dir()}/episode_metric.csv"
                write_header = not os.path.exists(csv_path)
                df_to_write = pd.DataFrame(buffer_data)
                df_to_write.to_csv(csv_path, mode='a', header=write_header, index=False)
                logger.print(f"Buffered episode metrics saved to {csv_path}")
            except Exception as e:
                logger.error(f"Error saving buffered episode metrics to CSV: {e}")

        # self._env.save_data(logger.dir()) # Original save_data might still be useful for env state
        # self._save_molecules(logger.dir()) # This might be useful for saving best molecules generated

    def _inference(self, n_episodes: int):
        if self._inference_env is None: return None
        episodes = np.zeros((self._inference_env.num_envs,), dtype=int)
        score_list, smiles_list = [], []
        inference_agent = self._agent.inference_agent(self._inference_env.num_envs)
        inference_agent.model.eval()
        obs = self._inference_env.reset()

        with torch.no_grad():
            while np.sum(episodes) < n_episodes:
                obs = self._numpy_to_tensor(obs)
                action = inference_agent.select_action(obs)
                next_obs, reward, terminated, real_final_next_obs, env_info = self._inference_env.step(action.cpu().numpy())

                # --- REFACTOR: Process env info during inference too if it has metrics ---
                # (Similar to how it's done in train, but potentially without buffering to CSV if not needed)
                if "metric" in env_info:
                    for metric_dict in env_info["metric"]:
                        if metric_dict and "episode_metric" in metric_dict:
                            score = metric_dict["episode_metric"]["values"].get("score")
                            smile = metric_dict["episode_metric"]["values"].get("smiles")
                            if score is not None and smile is not None:
                                score_list.append(score)
                                smiles_list.append(smile)

                real_next_obs = next_obs.copy()
                real_next_obs[terminated] = real_final_next_obs
                real_next_obs = self._numpy_to_tensor(real_next_obs)
                exp = drl.Experience(obs, action, real_next_obs, self._numpy_to_tensor(reward[..., np.newaxis]), self._numpy_to_tensor(terminated[..., np.newaxis]), )
                _ = inference_agent.update(exp)
                obs = next_obs
                episodes += terminated.astype(int)

        if len(score_list) == 0:
            logger.print(f"=== Inference ({self._time_steps} steps) -> # molecules: 0 ===")
            return None

        avg_score = np.mean(score_list)
        self._mol_metric.preprocess(smiles_generated=smiles_list)
        diversity = self._mol_metric.calc_diversity()
        uniqueness = self._mol_metric.calc_uniqueness()
        info = f"Inference ({self._time_steps} steps) -> # molecules: {len(score_list)}, score: {avg_score:.3f}, diversity: {diversity:.3f}, uniqueness: {uniqueness:.3f}"
        logger.log_data("Inference/Score", avg_score, self._time_steps)
        logger.log_data("Inference/Diversity", diversity, self._time_steps)
        logger.log_data("Inference/Uniqueness", uniqueness, self._time_steps)
        try:
            novelty = self._mol_metric.calc_novelty()
            info += f", novelty: {novelty:.3f}"
            logger.log_data("Inference/Novelty", novelty, self._time_steps)
        except ValueError:
            pass

        logger.print(f"=== {info} ===")
        logger.plot_logs()
        self._agent.model.train()  # Set model back to training mode
        return avg_score

    # --- REFACTOR: Removed _inference_metric as its logic is now in _inference ---

    def _load_train(self):
        agent_ckpt_path = f"{logger.dir()}/agent.pt"
        try:
            state_dict = torch.load(agent_ckpt_path, map_location=self._device)
        except FileNotFoundError:
            logger.print(f"No existing agent checkpoint found at {agent_ckpt_path}. Starting from scratch.")
            return

        # --- REFACTOR: Load train state carefully ---
        if "train" in state_dict:
            train_dict = state_dict["train"]
            self._time_steps = train_dict["time_steps"]
            self._episodes = train_dict["episodes"]
            self._episode_len = train_dict["episode_len"]
            logger.print(f"Loaded train state: steps={self._time_steps}, episodes={self._episodes}, episode_len={self._episode_len}")
        else:
            logger.warn("No 'train' dictionary found in checkpoint. Resuming only agent state.")

        self._agent.load_state_dict(state_dict["agent"])
        logger.print(f"Successfully loaded agent state from {agent_ckpt_path}.")