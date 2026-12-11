/* Test from https://github.com/brycewang-stanford/StatsPAI/issues/60 */
/* Each submission saves its log and HTML results in the SAS user's home folder. */
%let run_id = %sysfunc(datetime(), b8601dt15.);
%let file_prefix = %sysget(HOME)/issue60_percentile_&run_id;

proc printto log="&file_prefix..log" new;
run;
options source notes;
%put NOTE: SAS version = &sysvlong4;
%put NOTE: Operating system = &sysscp;

ods html5(id=issue60) file="&file_prefix..html";
footnote "SAS &sysvlong4";

data example;
  do x = 1 to 100;
    output;
  end;
run;

proc univariate data=example noprint;
  var x;
  output out=cutoff pctlpts=7 pctlpre=p;
run;

title "7th percentile of the integers 1 through 100 (default)";
proc print data=cutoff noobs;
  var p7;
run;

proc univariate data=example noprint pctldef=5;
  var x;
  output out=cutoff5 pctlpts=7 pctlpre=p;
run;

title "7th percentile of the integers 1 through 100 (PCTLDEF=5)";
proc print data=cutoff5 noobs;
  var p7;
run;

/* Echo the stored procedure outputs into the log at full display precision. */
data _null_;
  set cutoff;
  put 'Default P7 = ' p7 best32.;
run;
data _null_;
  set cutoff5;
  put 'PCTLDEF=5 P7 = ' p7 best32.;
run;

ods html5(id=issue60) close;
title;
footnote;
proc printto;
run;
%put NOTE: Saved SAS log to &file_prefix..log;
%put NOTE: Saved SAS results to &file_prefix..html;
