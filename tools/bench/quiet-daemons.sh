#!/usr/bin/env bash
# Keep Apple's background analysis daemons off a benchmark Mac: they take CPU in the middle of rows
# (docs/benchmark-method.md, "Quiet macOS analysis daemons"). Run it on the benchmark Mac itself. Not for a Mac you
# use day to day: Photos analysis, Spotlight's knowledge and per-app indexes and Find My scanning stop working.
#
# 2026-12-16/17 on the benchmark Macs: spotlightknowledged at 43-60 % CPU (584 launches) with Spotlight indexing off
# (`mdutil -a -i off` does not cover it) and the job disabled in the gui/ domain (it launches from user/);
# mediaanalysisd at ~108 % for a minute, with cloudphotod and photoanalysisd running (the Macs were signed in to
# iCloud); corespotlightd at 156 % (CoreSpotlight's per-app index), searchpartyd at 40-80 % (Find My network scanning,
# a root daemon), biomesyncd, and launchd churn from relaunching all of them. SIP refuses `launchctl bootout` of these.
# `launchctl disable` in both domains marks them off, but a job that is already loaded is still relaunched by XPC
# events until the next login or reboot. So this also installs a LaunchAgent that SIGSTOPs them every 20 s: a stopped
# process still exists, so launchd does not relaunch it, and it uses no CPU. A frozen daemon counts as quiet.
#
#   tools/bench/quiet-daemons.sh            disable the user-domain jobs, install the freezer, stop them, verify
#   tools/bench/quiet-daemons.sh --check    verify only
#   tools/bench/quiet-daemons.sh --system   with sudo: disable the system-domain job (searchpartyd)
# Files: $QUIET_DIR [~/.cache/quiet-daemons] (freezer script and log), ~/Library/LaunchAgents/$QUIET_LABEL.plist
# (QUIET_LABEL [local.quiet-daemons.freeze]).
# Undo: launchctl bootout gui/$(id -u)/$QUIET_LABEL, remove its plist, pkill -CONT the daemons, and
# launchctl enable user/$(id -u)/com.apple.<label> and gui/$(id -u)/com.apple.<label> for each label below.
set -uo pipefail
QUIET_DIR=${QUIET_DIR:-$HOME/.cache/quiet-daemons}
QUIET_LABEL=${QUIET_LABEL:-local.quiet-daemons.freeze}
LABELS="spotlightknowledged spotlightknowledged.updater photoanalysisd mediaanalysisd cloudphotod corespotlightd corespotlightservice managedcorespotlightd biomesyncd icloud.searchpartyuseragent"
SYSLABELS="icloud.searchpartyd"
FREEZE="spotlightknowledged photoanalysisd mediaanalysisd cloudphotod mediaanalysisd-access corespotlightd biomesyncd searchpartyuseragent"
check=no
case ${1:-} in
  --check) check=yes ;;
  --system)
    # SIP may refuse a label: that is reported, not fatal
    sudo bash -c "for l in $SYSLABELS; do launchctl disable system/com.apple.\$l && echo \"disabled \$l\" || echo \"SIP refused \$l\"; done
      pkill -x searchpartyd
      launchctl print-disabled system | grep -E '$(echo $SYSLABELS | tr ' ' '|')' || echo 'not listed as disabled'"
    exit $? ;;
  "") ;;
  *) echo "usage: $0 [--check | --system]" >&2; exit 2 ;;
esac
u=$(id -u)
if [[ $check == no ]]; then
  for l in $LABELS; do
    for d in gui user; do launchctl disable "$d/$u/com.apple.$l" 2>/dev/null; done
  done
  mkdir -p "$QUIET_DIR" ~/Library/LaunchAgents
  cat > "$QUIET_DIR/freeze-daemons.sh" <<SH
#!/bin/bash
# Installed by eryth tools/bench/quiet-daemons.sh: SIGSTOP Apple analysis daemons so XPC can't relaunch them.
for n in $FREEZE; do
  for p in \$(pgrep -x "\$n"); do
    case \$(ps -o stat= -p "\$p") in T*) ;; *) kill -STOP "\$p" && echo "\$(date '+%F %T') froze \$n \$p" ;; esac
  done
done
SH
  chmod +x "$QUIET_DIR/freeze-daemons.sh"
  pl=~/Library/LaunchAgents/$QUIET_LABEL.plist
  cat > "$pl" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$QUIET_LABEL</string>
  <key>ProgramArguments</key><array><string>/bin/bash</string><string>$QUIET_DIR/freeze-daemons.sh</string></array>
  <key>StartInterval</key><integer>20</integer>
  <key>RunAtLoad</key><true/>
  <key>LimitLoadToSessionType</key><array><string>Aqua</string><string>Background</string></array>
  <key>StandardOutPath</key><string>$QUIET_DIR/freeze-daemons.log</string>
  <key>StandardErrorPath</key><string>$QUIET_DIR/freeze-daemons.log</string>
</dict></plist>
PL
  dom=gui/$u; launchctl print "$dom" >/dev/null 2>&1 || dom=user/$u     # no GUI login after an unattended reboot
  launchctl bootout "$dom/$QUIET_LABEL" 2>/dev/null; launchctl bootstrap "$dom" "$pl"
  pkill -x spotlightknowledged; pkill -f spotlightknowledged.updater; pkill -x photoanalysisd
  pkill -x mediaanalysisd; pkill -x cloudphotod
  pkill -x corespotlightd; pkill -x biomesyncd; pkill -x searchpartyuseragent
  # photoanalysisd can take >5 s to exit on SIGTERM: wait, then kill again
  for _ in 1 2 3 4; do pgrep -qx photoanalysisd || pgrep -qx mediaanalysisd || pgrep -qx cloudphotod || break; sleep 5
    pkill -x photoanalysisd; pkill -x mediaanalysisd; pkill -x cloudphotod; done
fi
# verify: disabled in the user domain and not running
bad=""
for l in $LABELS; do
  launchctl print-disabled "user/$u" | grep -q "\"com.apple.$l\" => disabled" || bad="$bad $l(enabled)"
done
for n in spotlightknowledged photoanalysisd mediaanalysisd cloudphotod corespotlightd biomesyncd searchpartyuseragent; do
  for p in $(pgrep -x "$n"); do [[ $(ps -o stat= -p "$p") == T* ]] || bad="$bad $n(running)"; done
done
{ launchctl print "gui/$u/$QUIET_LABEL" || launchctl print "user/$u/$QUIET_LABEL"; } >/dev/null 2>&1 \
  || bad="$bad freeze-daemons(not loaded)"
if [[ -z $bad ]]; then echo "quiet: OK"; else echo "NOT QUIET:$bad"; exit 1; fi
