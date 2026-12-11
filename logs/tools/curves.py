"""Attach a run's log to a policy so the web draws its training curves. usage: curves.py <policy folder> <log>. Fails loudly if it has none."""
import sys,os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import WEB_REPO; sys.path.append(WEB_REPO)
from legged_gym.control.training import attach_training_log
m=attach_training_log(os.path.abspath(sys.argv[1]),os.path.abspath(sys.argv[2]))
if not m: sys.exit("NO CURVES in "+sys.argv[2])
s=m["series"]; print(sys.argv[1],len(s),"points, iterations",s[0]["iteration"],"-",s[-1]["iteration"],"; reward",round(s[0]["reward"],1),"->",round(s[-1]["reward"],1),";",sum(k.startswith("rew_") for k in s[0]),"reward terms")
