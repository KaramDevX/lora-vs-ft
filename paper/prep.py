import re,sys
t=open('paper.md').read()
# drop cover block (everything before first '---' line) -> handled by LaTeX title page
t=t.split('\n---\n',1)[1]
# equations
t=re.sub(r"```latex\n(.*?)\n```", lambda m: "$$\n"+m.group(1).strip()+"\n$$", t, flags=re.S)
# math replacements
rep={
 "dₛ = Acc\\_LoRA(s) − Acc\\_FT(s)": r"$d_s = \mathrm{Acc}_{\mathrm{LoRA}}(s) - \mathrm{Acc}_{\mathrm{FT}}(s)$",
 "‖ΔW‖²\\_F / ‖ΔW‖²₂": r"$\lVert\Delta W\rVert_F^2 / \lVert\Delta W\rVert_2^2$",
 "G = (Acc\\_method − Acc\\_head)/(Acc\\_FT − Acc\\_head)": r"$G = (\mathrm{Acc}_{\mathrm{method}} - \mathrm{Acc}_{\mathrm{head}})/(\mathrm{Acc}_{\mathrm{FT}} - \mathrm{Acc}_{\mathrm{head}})$",
 "W₀": r"$W_0$", "Pₜ": r"$P_t$", "(α/r)BA": r"$(\alpha/r)BA$",
}
for a,b in rep.items():
    if a not in t: print("MISSING:",a,file=sys.stderr)
    t=t.replace(a,b)
# figures
figs={
 r"\*Diagram: LoRA trains.*?\*": "![](../lora-vs-ft-git/docs/fig1_lora.png){width=85%}",
 r"&#91;image: Fig\. 2:.*?\\\]": "![](../lora-vs-ft-git/figures/fig2_accuracy_vs_params.png){width=100%}",
 r"&#91;image: Fig\. 3:.*?\\\]": "![](../lora-vs-ft-git/figures/fig4_lr_sensitivity.png){width=100%}",
 r"&#91;image: Fig\. 4:.*?\\\]": "![](../lora-vs-ft-git/figures/fig6_oracle_all_tasks.png){width=100%}",
}
for a,b in figs.items():
    t,n=re.subn(a,lambda m:b,t)
    if n!=1: print("FIG",a,n,file=sys.stderr)
# make captions follow image as separate paragraph (already). abstract into environment
t=t.replace("**Abstract.** ","\\begin{abstract}\n",1)
i=t.index("\\begin{abstract}"); j=t.index("\n\n",i)
t=t[:j]+"\n\\end{abstract}\n"+t[j:]
# headings: strip manual numbers, let LaTeX number? keep manual numbers, unnumbered sections
open('body.md','w').write(t)
t=open('body.md').read()
sup=str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹','0123456789')
t=re.sub(r'(\d+)⁻([⁰¹²³⁴⁵⁶⁷⁸⁹]+)', lambda m: '$'+m.group(1)+'^{-'+m.group(2).translate(sup)+'}$', t)
open('body.md','w').write(t)
t=open('body.md').read()
lines=t.split('\n')
W={'| LoRA | Task | Mean diff.':[8,7,8,18,3,12,9,9],
   '| Ablation | Task |':[11,6,26,15,24,7],
   '| Hypothesis | Outcome':[44,14,32],
   '| Method | Trainable params':[26,16,12,12,12,12],
   '| Task | Accuracy vs FT':[10,13,11,12,15,15,13]}
for i,l in enumerate(lines):
    for k,w in W.items():
        if l.startswith(k):
            assert lines[i+1].startswith('| ---'), k
            assert lines[i+1].count('---')==len(w),(k,lines[i+1])
            lines[i+1]='|'+'|'.join('-'*x for x in w)+'|'
open('body.md','w').write('\n'.join(lines))
