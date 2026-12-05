#!/bin/bash
echo "=== 1. Are epb/epmat files anywhere? ==="
find . -maxdepth 2 \( -name "*.epb*" -o -name "*.epmatwp*" -o -name "*.fmt" \) 2>/dev/null

echo ""
echo "=== 2. Disk space (chroot death often means disk full) ==="
df -h .
echo ""
du -sh . tmp/ 2>/dev/null

echo ""
echo "=== 3. What flags did 4a actually use? ==="
grep -E "epbwrite|epwwrite|epbread|epwread|eliashberg|ep_coupling" 04a_write.in 04b_eliash.in

echo ""
echo "=== 4. Any error messages in 04a? ==="
grep -iE "error|warn|not written|skip" 04a_write.out | head -20

echo ""
echo "=== 5. What does EPW 5.3.1 support? (man page or built-in) ==="
/usr/bin/epw.x --help 2>&1 | grep -iE "epbwrite|epwwrite|epread|epbread" || echo "  (no --help, checking strings)"
strings /usr/bin/epw.x 2>/dev/null | grep -iE "epbwrite|epwwrite" | head -10
