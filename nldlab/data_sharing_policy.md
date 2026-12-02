# Sharing your NLD-Lab results (policy version {policy_version})

NLD-Lab works entirely on your computer and never sends anything by itself. Sharing is optional: if you want
your results to help the research on how neural networks reproduce bifurcations, you can send them to
{maintainer_name}, who maintains NLD-Lab, at {maintainer_email}.

## What is shared

Only what you select and see in the preview on the Share page:

- the systems of the experiments you chose (equations, parameters, ranges and region), unless you keep a system private;
- for each trained model: its architecture, training and data settings, scores, and, if you include them,
  its learning curves and model file;
- the scorecards of analyses that involve only the models you chose, and their comparison figures;
- the training data, only if you include it (it can usually be regenerated from its settings and seed);
- the versions of Python, PyTorch and NLD-Lab, your operating system and GPU model, if you include them.

User names, computer names, folder paths and anything you did not select are never included.

## Private systems

If a system is unpublished, you can keep it private. Then only its structure is shared (number of states and
parameters, whether it is polynomial and of what degree, symmetry, whether it oscillates or is stiff) together
with the scores of the models. Its equations, names, model files, figures, true bifurcation points and training
data are left out.

## How it is sent

You send the contribution yourself, by email, with the zip file attached. Your email address and any name in
the email therefore become known to {maintainer_name}. They are used only to handle your contribution and are
never published or added to the dataset.

## How it is used

Contributions are combined into the {dataset_name}. It is used for scientific research on learning dynamical
systems with neural networks, including statistics, figures and tables in scientific papers, and it is published
(for example on Zenodo) so that others can check and reuse the results.

## Credit

Credit is given through the dataset. Every paper that uses it cites the {dataset_name}. If you give your name
(and, optionally, your affiliation and ORCID), you are listed among the contributors in the dataset's record.
Contributors are not individually acknowledged or offered authorship in the papers. You can contribute
anonymously: then no name is recorded.

## License

You choose the license of your contribution:

- **CC BY 4.0** (Creative Commons Attribution 4.0): anyone may reuse it if they cite the dataset;
- **CC0 1.0** (Creative Commons Zero): public domain, reuse without conditions.

The combined dataset is published under CC BY 4.0, unless every contribution in it is CC0.

## Withdrawal

When you prepare a contribution, the app gives you a contribution ID and a private withdrawal key, and keeps
them on your computer (Share page, "Your contributions"). To withdraw, send the withdrawal email prepared there
to {maintainer_email}. Your contribution is then deleted from the collection and left out of every later
version of the dataset and every later analysis. Results already published (a released dataset version or a
published paper) cannot be recalled.

## Contact

Questions about this policy or your contribution: {maintainer_email}.
