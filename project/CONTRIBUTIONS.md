# Individual contributions

## Joshua

My main responsibility was developing the Minesweeper environment and the rule-based baseline. I worked on the 9 × 9 board with 10 mines, including mine placement, clue generation, automatic revealing of neighboring safe cells, and win and loss conditions. I also worked on the reward system and action masking so that agents could select only covered squares without knowing where the mines were located. For the logical baseline, I focused on using visible clues to identify guaranteed safe cells and mines, with guessing when no further deductions were possible. This provided a reference for evaluating the reinforcement learning agents. In the follow-up experiment, our team extended this approach with minimum-risk reasoning and hybrid policies. I also contributed to checking the game logic, reviewing our experimental results, and preparing the final report and presentation.

## Ibrahim

My main responsibility was the deep Q-network (DQN) agent and the comparison between sparse and shaped rewards. The DQN used the visible clues to score each covered square and choose its next move. My focus was on whether giving the agent a small bonus for each safe square it revealed would help it win more games. We trained both reward versions for the same number of decisions and tested them on the same boards. I compared their win rates because the bonus could increase the agent’s score even in a game it lost. I also helped prepare the final presentation and report, including explaining how we tested reward shaping and what we learned from the comparison.

## Morgan

I worked on the PPO agent and helped evaluate the performance of our different agents. I helped integrate MaskablePPO into our Minesweeper environment and made sure that the agent could only select squares that had not already been revealed. I also worked on making our experiments fair by testing each agent on the same boards with the same starting square. I collected data on win rates, the percentage of safe cells revealed, and the number of moves made per game. I helped analyze why PPO struggled and how it compared to our other approaches. I also contributed to creating graphs, interpreting our results, and preparing the final report and presentation.
