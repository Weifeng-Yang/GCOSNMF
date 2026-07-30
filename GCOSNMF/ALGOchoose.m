% Input.
% var         : Initial matrices
% ngmar       : Decomposed data matrix
% aa          : Cardinality bound of the basis matrix
% The remaining parameters are explained the same as the 'main_Run_me' function

% Output.
% vars        : Factor matrices resulting from the final iterative result
% loss        : Array of loss functions generated during iteration
% tr          : Runtime array during iteration

function [data,varss]=ALGOchoose(var,ngmar,aa,maxiteropt,flag,stopindex,r,alphat,lamda)

if(flag==1)
vars={double(ngmar)};
loss=0;
tr=0;
varss{1}=vars;
lossdata=loss;
trdata=tr;



elseif(flag==3)
[vars,loss,tr]=SemiNMF(var,ngmar,maxiteropt,stopindex,r);
varss{1}=vars;
lossdata=loss;
trdata=tr;





elseif(flag==5)
[vars,loss,tr]=DHGLpSNMF(var,ngmar,maxiteropt,stopindex,r,0.005,0.8);
varss{1}=vars;
lossdata=loss;
trdata=tr;





elseif(flag==12)
[vars,loss,tr]=GCOSNMF(var,ngmar,aa,maxiteropt,stopindex,r,alphat);
varss{1}=vars;
lossdata=loss;
trdata=tr;





elseif(flag==14)
[vars,loss,tr]=SemiGNMFSCV(var,ngmar,maxiteropt,stopindex,100,1);
varss{1}=vars;
lossdata=loss;
trdata=tr;





elseif(flag==15)
[vars,loss,tr]=GNMFOS(var,ngmar,maxiteropt,stopindex,r,100);
varss{1}=vars;
lossdata=loss;
trdata=tr;





elseif(flag==16)
[vars,loss,tr]=SemiGNMFOSV(var,ngmar,maxiteropt,stopindex,100,0.01,1000);
varss{1}=vars;
lossdata=loss;
trdata=tr;





elseif(flag==17)
[vars,loss,tr]=L1GCOSNMF(var,ngmar,maxiteropt,stopindex,r,alphat,lamda(1));
varss{1}=vars;
lossdata=loss;
trdata=tr;





elseif(flag==18)
[vars,loss,tr]=GCOSNMF(var,ngmar,numel(var{1}),maxiteropt,stopindex,r,alphat);
varss{1}=vars;
lossdata=loss;
trdata=tr;





elseif(flag==19)
[vars,loss,tr]=GCOSNMF(var,ngmar,aa,maxiteropt,stopindex,r,0);
varss{1}=vars;
lossdata=loss;
trdata=tr;



end


data{1}=lossdata;
data{2}=trdata;






end
