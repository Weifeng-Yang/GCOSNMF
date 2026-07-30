%% Proximal projection function
% X : Zero matrix with the same size as U
% U : Matrix before projection
% a : Maximum number of non-zero elements
%
% The function retains the a largest entries of U and projects the result
% onto the nonnegative orthant. IX records the sorted linear indices.

function [X,IX]=PROX(X,U,a)

S=U(:);
[~,IX]=sort(S(:),'descend');
a=min(max(round(a),0),length(IX));

if(a>0)
    X(IX(1:a))=U(IX(1:a));
end

X(X<0)=0;

end
