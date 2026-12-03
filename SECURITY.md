# Security policy
This is a research/simulation package with no network services. Relevant issues would be, for example, unsafe file handling in the experiment runner or a vulnerable dependency.

## Reporting a vulnerability
Please **do not** put vulnerability details in a public issue.
1. **Preferred - GitHub private vulnerability reporting:** open the repository's **Security** tab and choose **Report a vulnerability** (direct link: https://github.com/DasDivyanshu/robot-dynamics-sim2real/security/advisories/new). This only works once the maintainer has enabled private vulnerability reporting for the repository; if you do not see the button, use option 2.
2. **Fallback:** open a public issue titled "Security contact request" that contains **no technical details**, and mention @DasDivyanshu. The maintainer will then arrange a private way to receive the report.

Please include steps to reproduce, the affected version, and the impact you expect. Reports are handled on a best-effort basis; there is no formal response-time guarantee.

Notebooks and YAML configs are executed/loaded as code and data from the repository: only run notebooks and configs you trust.
