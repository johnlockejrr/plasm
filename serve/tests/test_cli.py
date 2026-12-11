import os, sys, tempfile, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import test_tokenizer
d = tempfile.mkdtemp(); g = os.path.join(d, "t.gguf"); test_tokenizer.make_gguf(g)
fake = os.path.join(d, "fake"); open(fake, "w").write("#!/bin/sh\nexec %s -I %s\n" % (sys.executable, os.path.join(HERE, "fake_engine.py"))); os.chmod(fake, 0o755)
r = subprocess.run([sys.executable, "-m", "plasm_serve.cli", "--engine", fake, "--gguf", g, "--prompt", "hello world", "--max-new", "8", "--seed", "1"],
                   cwd=os.path.join(HERE, ".."), capture_output=True, text=True, timeout=60, env={"PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": os.path.join(HERE, "..")})
assert r.returncode == 0, r.stderr
assert "8 new tokens" in r.stderr and "profile" in r.stderr, r.stderr
print("cli test OK")
