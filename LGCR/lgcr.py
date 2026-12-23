def solve(q,ask):
    log={}
    def run(role,*args):
        x='\n'.join((role,q,*args))
        y=ask(role,x)
        log[role]=(x,y)
        return y
    p=run('Plan')
    c=run('Extract',p)
    a=run('Solve',p,c)
    b=run('Alternative',p,c,a)
    e=run('Verify',c,a,b)
    return run('Judge',p,c,a,b,e),log
