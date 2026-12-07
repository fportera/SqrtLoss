nohup time -o time.rice.txt python3 -u rice.py 42 > res.rice.txt &
nohup time -o time.rice_u.txt python3 -u rice_u.py 42 > res.rice_u.txt &
nohup time -o time.rice_u_tri.txt python3 -u rice_u_tri.py 42 > res.rice_u_tri.txt &
nohup time -o time.rice_u_tri_uncond.txt python3 -u rice_u_tri_uncond.py 42 > res.rice_u_tri_uncond.txt &
nohup time -o time.rice_n_tri_uncond.txt python3 -u rice_n_tri_uncond.py 42 > res.rice_n_tri_uncond.txt &

nohup time -o time.spambase.txt python3 -u spambase.py 42 > res.spambase.txt &
nohup time -o time.spambase_u.txt python3 -u spambase_u.py 42 > res.spambase_u.txt &
nohup time -o time.spambase_u_tri.txt python3 -u spambase_u_tri.py 42 > res.spambase_u_tri.txt &
nohup time -o time.spambase_u_tri_uncond.txt python3 -u spambase_u_tri_uncond.py 42 > res.spambase_u_tri_uncond.txt &
nohup time -o time.spambase_n_tri_uncond.txt python3 -u spambase_n_tri_uncond.py 42 > res.spambase_n_tri_uncond.txt &
